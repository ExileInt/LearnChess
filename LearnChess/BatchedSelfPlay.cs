using System;
using System.Collections.Generic;
using System.Collections.Concurrent;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using TorchSharp;
using ChessChallenge.Chess;

namespace LearnChess
{
    public record TrainingExample(float[,,] Planes, float[] Policy, float Value);

    public class MctsNode
    {
        public Move Move { get; }
        public MctsNode Parent { get; }
        public float Prior { get; }
        public int N { get; set; }
        public float W { get; set; }
        public float Q => N > 0 ? W / N : 0f;

        public MctsNode[] Children;
        public bool IsExpanded => Children != null;
        public bool IsTerminal { get; set; }
        public float TerminalValue { get; set; }

        public MctsNode(Move move, MctsNode parent, float prior)
        {
            Move = move; Parent = parent; Prior = prior;
        }
    }

    public class GameCtx
    {
        public Board Board = new();
        public MoveGenerator MoveGen = new();
        public MctsNode Root;
        public MctsNode CurrentLeaf;
        public List<(float[,,] planes, float[] policy)> History = new();
        public List<string> UciMoves = new();
        public int MoveNum = 0;
        public bool IsFinished = false;
        public bool NeedsGpu = false;

        // OPTYMALIZACJE CPU: Bezalokacyjny bufor ruchów i prywatny generator losowy!
        public Move[] TempMovesBuffer = new Move[256];
        public int TempMovesCount = 0;
        public Random Rng = new Random(Guid.NewGuid().GetHashCode());

        public GameCtx()
        {
            Board.LoadStartPosition();
            Root = new MctsNode(new Move(), null, 1f);
        }

        public void SelectLeaf()
        {
            CurrentLeaf = Root;
            while (CurrentLeaf.IsExpanded && !CurrentLeaf.IsTerminal)
            {
                float parentSqrt = MathF.Sqrt(CurrentLeaf.N);
                float bestUcb = float.NegativeInfinity;
                MctsNode bestChild = null;

                foreach (var c in CurrentLeaf.Children)
                {
                    float ucb = c.Q + 2.5f * c.Prior * parentSqrt / (1 + c.N);
                    if (ucb > bestUcb)
                    {
                        bestUcb = ucb;
                        bestChild = c;
                    }
                }
                CurrentLeaf = bestChild;
                Board.MakeMove(CurrentLeaf.Move, false);
            }
        }

        public void EvaluateLeaf(float[] flatBuffer, int baseOffset)
        {
            if (CurrentLeaf.IsTerminal)
            {
                NeedsGpu = false;
                ExpandAndBackprop(null, CurrentLeaf.TerminalValue);
                return;
            }
            if (Board.currentGameState.fiftyMoveCounter >= 100 || Board.IsRepeatedPosition())
            {
                CurrentLeaf.IsTerminal = true;
                CurrentLeaf.TerminalValue = 0f;
                CurrentLeaf.Children = Array.Empty<MctsNode>();
                NeedsGpu = false;
                ExpandAndBackprop(null, 0f);
                return;
            }

            Span<Move> moves = stackalloc Move[256];
            moves.Clear();
            MoveGen.GenerateMoves(Board, moves, true);
            int count = 0; while (count < moves.Length && !moves[count].IsNull) count++;

            if (count == 0)
            {
                float val = Board.IsInCheck() ? -1f : 0f;
                CurrentLeaf.IsTerminal = true;
                CurrentLeaf.TerminalValue = val;
                CurrentLeaf.Children = Array.Empty<MctsNode>();
                NeedsGpu = false;
                ExpandAndBackprop(null, val);
                return;
            }

            // Zero alokacji (brak .ToArray())
            moves.Slice(0, count).CopyTo(TempMovesBuffer);
            TempMovesCount = count;
            NeedsGpu = true;

            FillPlane(Board.pieceBitboards[PieceHelper.Pawn | PieceHelper.White], flatBuffer, baseOffset + 0 * 64);
            FillPlane(Board.pieceBitboards[PieceHelper.Knight | PieceHelper.White], flatBuffer, baseOffset + 1 * 64);
            FillPlane(Board.pieceBitboards[PieceHelper.Bishop | PieceHelper.White], flatBuffer, baseOffset + 2 * 64);
            FillPlane(Board.pieceBitboards[PieceHelper.Rook | PieceHelper.White], flatBuffer, baseOffset + 3 * 64);
            FillPlane(Board.pieceBitboards[PieceHelper.Queen | PieceHelper.White], flatBuffer, baseOffset + 4 * 64);
            FillPlane(Board.pieceBitboards[PieceHelper.King | PieceHelper.White], flatBuffer, baseOffset + 5 * 64);

            FillPlane(Board.pieceBitboards[PieceHelper.Pawn | PieceHelper.Black], flatBuffer, baseOffset + 6 * 64);
            FillPlane(Board.pieceBitboards[PieceHelper.Knight | PieceHelper.Black], flatBuffer, baseOffset + 7 * 64);
            FillPlane(Board.pieceBitboards[PieceHelper.Bishop | PieceHelper.Black], flatBuffer, baseOffset + 8 * 64);
            FillPlane(Board.pieceBitboards[PieceHelper.Rook | PieceHelper.Black], flatBuffer, baseOffset + 9 * 64);
            FillPlane(Board.pieceBitboards[PieceHelper.Queen | PieceHelper.Black], flatBuffer, baseOffset + 10 * 64);
            FillPlane(Board.pieceBitboards[PieceHelper.King | PieceHelper.Black], flatBuffer, baseOffset + 11 * 64);

            if (Board.IsWhiteToMove)
            {
                for (int i = 0; i < 64; i++) flatBuffer[baseOffset + 12 * 64 + i] = 1f;
            }
        }

        public void ExpandAndBackprop(float[] policyFlat, float value)
        {
            if (NeedsGpu && TempMovesCount > 0)
            {
                CurrentLeaf.Children = new MctsNode[TempMovesCount];

                float[] noises = null;
                if (CurrentLeaf == Root)
                {
                    noises = new float[TempMovesCount];
                    float sum = 0;
                    for (int j = 0; j < TempMovesCount; j++) { noises[j] = SampleGamma(0.3f); sum += noises[j]; }
                    for (int j = 0; j < TempMovesCount; j++) { noises[j] /= sum; }
                }

                for (int i = 0; i < TempMovesCount; i++)
                {
                    var m = TempMovesBuffer[i];
                    int idx = MoveEncoder.MoveToIndex(m, Board.IsWhiteToMove);
                    float prior = idx < MoveEncoder.PolicySize ? policyFlat[idx] : 1f / TempMovesCount;
                    if (CurrentLeaf == Root) prior = 0.75f * prior + 0.25f * noises[i];

                    CurrentLeaf.Children[i] = new MctsNode(m, CurrentLeaf, prior);
                }
                TempMovesCount = 0; // Reset bufora
            }

            var current = CurrentLeaf;
            while (current != null)
            {
                current.N++;
                value = -value;
                current.W += value;
                if (!current.Move.IsNull) Board.UndoMove(current.Move, false);
                current = current.Parent;
            }
        }

        public void PlaySampledMove()
        {
            float temperature = MoveNum < 30 ? 1f : 0.01f;
            float[] pi = new float[MoveEncoder.PolicySize];
            Move bestMove = Move.NullMove;

            if (Root.Children != null && Root.Children.Length > 0)
            {
                if (temperature < 0.01f)
                {
                    int bestN = -1; MctsNode bestChild = null;
                    foreach (var c in Root.Children) { if (c.N > bestN) { bestN = c.N; bestChild = c; } }
                    pi[MoveEncoder.MoveToIndex(bestChild.Move, Board.IsWhiteToMove)] = 1f;
                }
                else
                {
                    float sum = 0;
                    foreach (var c in Root.Children) sum += MathF.Pow(c.N, 1f / temperature);
                    foreach (var c in Root.Children)
                    {
                        int idx = MoveEncoder.MoveToIndex(c.Move, Board.IsWhiteToMove);
                        pi[idx] = MathF.Pow(c.N, 1f / temperature) / sum;
                    }
                }

                // Dodajemy do historii tylko, jeśli wykonaliśmy poprawne obliczenia
                History.Add((Board.ToInputPlanes(), pi));

                float total = 0;
                foreach (var c in Root.Children) total += pi[MoveEncoder.MoveToIndex(c.Move, Board.IsWhiteToMove)];
                float r = Rng.NextSingle() * total;
                float cumulative = 0;
                foreach (var c in Root.Children)
                {
                    cumulative += pi[MoveEncoder.MoveToIndex(c.Move, Board.IsWhiteToMove)];
                    if (r <= cumulative) { bestMove = c.Move; break; }
                }
                if (bestMove.IsNull) bestMove = Root.Children[^1].Move;
            }

            // OBRONA PRZED NULL MOVE (Gra została zakończona cicho przez MCTS, np. Remis przez powtórzenie)
            if (bestMove.IsNull)
            {
                BatchedSelfPlayManager.SaveCompletedGame(this, 0f); // Traktujemy to jako remis
                if (BatchedSelfPlayManager.GlobalFinishedGames < BatchedSelfPlayManager.TargetGames)
                {
                    Board.LoadStartPosition();
                    Root = new MctsNode(new Move(), null, 1f);
                    History.Clear();
                    UciMoves.Clear();
                    MoveNum = 0;
                }
                else IsFinished = true;
                
                return; // Zakończ funkcję bez wywoływania MakeMove!
            }

            UciMoves.Add(bestMove.UciString());
            Board.MakeMove(bestMove, false);
            Root = new MctsNode(new Move(), null, 1f); 
            MoveNum++;

            float? res = Board.GameResult(MoveGen);
            
            // WYŁAPUJEMY POWTÓRZENIE POZYCJI NATYCHMIAST PO RUCHU
            if (res.HasValue || MoveNum >= 120 || Board.IsRepeatedPosition())
            {
                float finalRes = res ?? 0f;
                BatchedSelfPlayManager.SaveCompletedGame(this, finalRes);

                // EVERGREEN SLOT - Reaktywacja
                if (BatchedSelfPlayManager.GlobalFinishedGames < BatchedSelfPlayManager.TargetGames)
                {
                    Board.LoadStartPosition();
                    Root = new MctsNode(new Move(), null, 1f);
                    History.Clear();
                    UciMoves.Clear();
                    MoveNum = 0;
                }
                else
                {
                    IsFinished = true;
                }
            }
        }

        private void FillPlane(ulong bits, float[] buffer, int offset)
        {
            while (bits != 0)
            {
                int sq = System.Numerics.BitOperations.TrailingZeroCount(bits);
                buffer[offset + sq] = 1f;
                bits &= bits - 1;
            }
        }

        // PRYWATNA MATEMATYKA (Brak kłódki wielowątkowej!)
        private float SampleGamma(float alpha)
        {
            if (alpha < 1.0f) { float u = Math.Max(1e-8f, Rng.NextSingle()); return SampleGamma(1.0f + alpha) * MathF.Pow(u, 1.0f / alpha); }
            float d = alpha - 1.0f / 3.0f; float c = 1.0f / MathF.Sqrt(9.0f * d);
            while (true)
            {
                float x = GetStdNormal(); float v = 1.0f + c * x;
                while (v <= 0f) { x = GetStdNormal(); v = 1.0f + c * x; }
                v = v * v * v;
                float u = Math.Max(1e-8f, Rng.NextSingle());
                if (u < 1.0f - 0.0331f * x * x * x * x) return d * v;
                if (MathF.Log(u) < 0.5f * x * x + d * (1.0f - v + MathF.Log(v))) return d * v;
            }
        }
        private float GetStdNormal()
        {
            float u1 = Math.Max(1e-8f, Rng.NextSingle()), u2 = Math.Max(1e-8f, Rng.NextSingle());
            return MathF.Sqrt(-2.0f * MathF.Log(u1)) * MathF.Sin(2.0f * MathF.PI * u2);
        }
    }

    public class BatchedSelfPlayManager
    {
        private AlphaZeroNet _net;
        private torch.Device _device;
        private int _batchSize;
        private float[] _flatBuffer;
        private torch.Tensor _gpuBuffer;

        public static volatile int TotalPositions = 0;
        public static volatile int GlobalFinishedGames = 0;
        public static int TargetGames = 256;
        
        // Zabezpieczony kontener na gotowe gry!
        public static ConcurrentBag<(List<TrainingExample> Examples, string Pgn, float Result)> CompletedGames = new();

        public BatchedSelfPlayManager(AlphaZeroNet net, torch.Device device, int batchSize)
        {
            _net = net;
            _device = device;
            _batchSize = batchSize;
            _flatBuffer = new float[batchSize * 17 * 64];
            _gpuBuffer = torch.zeros(new long[] { batchSize, 17, 8, 8 }, dtype: torch.float32, device: _device);
        }

        public static void SaveCompletedGame(GameCtx ctx, float result)
        {
            var examples = new List<TrainingExample>();
            foreach (var h in ctx.History)
            {
                bool wasWhite = examples.Count % 2 == 0;
                float z = wasWhite ? result : -result;
                examples.Add(new TrainingExample(h.planes, h.policy, z));
            }
            CompletedGames.Add((examples, GeneratePgn(ctx.UciMoves, result), result));
            Interlocked.Increment(ref GlobalFinishedGames);
        }

        public List<(List<TrainingExample> Examples, string Pgn, float Result)> PlayGames(int simulations = 100)
        {
            GlobalFinishedGames = 0;
            CompletedGames.Clear();

            GameCtx[] games = new GameCtx[_batchSize];
            for (int i = 0; i < _batchSize; i++) games[i] = new GameCtx();

            const int channels = 17;

            // Pętla obraca się dopóki nie nazbieramy globalnego wymogu gier
            while (GlobalFinishedGames < TargetGames)
            {
                for (int sim = 0; sim < simulations; sim++)
                {
                    Array.Clear(_flatBuffer, 0, _flatBuffer.Length);

                    Parallel.For(0, _batchSize, i =>
                    {
                        if (!games[i].IsFinished)
                        {
                            games[i].SelectLeaf();
                            games[i].EvaluateLeaf(_flatBuffer, i * channels * 64);
                        }
                    });

                    float[] policyFlat = null;
                    float[] valueFlat = null;

                    using (var d = torch.NewDisposeScope())
                    {
                        using var _ = torch.no_grad();
                        using var cpuBatch = torch.tensor(_flatBuffer).reshape(_batchSize, channels, 8, 8);
                        _gpuBuffer.copy_(cpuBatch);

                        var (policyTensor, valueTensor) = _net.forward(_gpuBuffer);
                        if (torch.cuda.is_available()) torch.cuda.synchronize();

                        using var policySoftmax = policyTensor.softmax(1).cpu();
                        using var valueCpu = valueTensor.reshape(-1).cpu();

                        policyFlat = policySoftmax.data<float>().ToArray();
                        valueFlat = valueCpu.data<float>().ToArray();
                    }
                    
                    Interlocked.Add(ref TotalPositions, _batchSize);

                    Parallel.For(0, _batchSize, i =>
                    {
                        if (!games[i].IsFinished && games[i].NeedsGpu)
                        {
                            var myPolicy = new float[MoveEncoder.PolicySize];
                            Array.Copy(policyFlat, i * MoveEncoder.PolicySize, myPolicy, 0, MoveEncoder.PolicySize);
                            games[i].ExpandAndBackprop(myPolicy, valueFlat[i]);
                        }
                    });
                }

                // Po zakończeniu cyklu MCTS wykonujemy ruch dla każdej żywej gry
                Parallel.For(0, _batchSize, i =>
                {
                    if (!games[i].IsFinished)
                    {
                        games[i].PlaySampledMove();
                    }
                });
            }

            return CompletedGames.ToList();
        }

        private static string GeneratePgn(List<string> uciMoves, float result)
        {
            var sb = new StringBuilder();
            sb.AppendLine("[Event \"LearnChess RL Self-Play\"]");
            sb.AppendLine($"[Result \"{(result > 0.5f ? "1-0" : (result < -0.5f ? "0-1" : "1/2-1/2"))}\"]\n");
            for (int i = 0; i < uciMoves.Count; i++) { if (i % 2 == 0) sb.Append($"{(i / 2) + 1}. "); sb.Append(uciMoves[i] + " "); }
            return sb.ToString();
        }
    }
}