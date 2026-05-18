using System;
using System.Linq;
using TorchSharp;
using ChessChallenge.Chess;

namespace LearnChess
{
    public class UciProtocol
    {
        private readonly AlphaZeroNet _net;
        private readonly torch.Device _device;
        private Board _board;
        private readonly MoveGenerator _mg = new();

        public UciProtocol(AlphaZeroNet net, torch.Device device)
        {
            _net = net;
            _device = device;
            _board = new Board();
            _board.LoadStartPosition();
        }

        public void Run()
        {
            string line;
            while ((line = Console.ReadLine()) != null)
            {
                var tokens = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                if (tokens.Length == 0) continue;

                var cmd = tokens[0].ToLower();

                if (cmd == "uci")
                {
                    Console.WriteLine("id name LearnChess AlphaZero");
                    Console.WriteLine("id author Kacper");
                    Console.WriteLine("uciok");
                }
                else if (cmd == "isready") Console.WriteLine("readyok");
                else if (cmd == "ucinewgame")
                {
                    _board = new Board();
                    _board.LoadStartPosition();
                }
                else if (cmd == "position") ParsePosition(tokens);
                else if (cmd == "go")
                {
                    // W trybie gry z człowiekiem możemy dać więcej symulacji (np. 800)
                    var bestMove = GetBestMoveMcts(_board, simulations: 800);
                    if (!bestMove.IsNull) Console.WriteLine($"bestmove {bestMove.UciString()}");
                }
                else if (cmd == "quit") { break; }
            }
        }

        private void ParsePosition(string[] tokens)
        {
            int movesIdx = Array.IndexOf(tokens, "moves");

            if (tokens.Length > 1 && tokens[1] == "startpos")
            {
                _board.LoadStartPosition();
            }
            else if (tokens.Length > 1 && tokens[1] == "fen")
            {
                int fenTokens = movesIdx >= 0 ? movesIdx - 2 : tokens.Length - 2;
                string fen = string.Join(" ", tokens.Skip(2).Take(fenTokens));
                _board.LoadPosition(fen);
            }

            if (movesIdx >= 0)
            {
                Span<Move> moves = stackalloc Move[256];
                for (int i = movesIdx + 1; i < tokens.Length; i++)
                {
                    _mg.GenerateMoves(_board, moves, true);
                    
                    for (int m = 0; m < moves.Length; m++)
                    {
                        if (moves[m].IsNull) break;
                        if (moves[m].UciString() == tokens[i])
                        {
                            _board.MakeMove(moves[m], false);
                            break;
                        }
                    }
                }
            }
        }

        // Synchroniczny, wyizolowany MCTS specjalnie dla protokołu UCI
        private Move GetBestMoveMcts(Board board, int simulations)
        {
            var root = new MctsNode(new Move(), null, 1f);
            float[] flatBuffer = new float[17 * 64];

            Span<Move> moves = stackalloc Move[256];
            for (int i = 0; i < simulations; i++)
            {
                var node = root;
                
                // 1. Traverse
                while (node.IsExpanded && !node.IsTerminal)
                {
                    float parentSqrt = MathF.Sqrt(node.N);
                    float bestUcb = float.NegativeInfinity;
                    MctsNode bestChild = null;

                    foreach (var c in node.Children)
                    {
                        float ucb = c.Q + 2.5f * c.Prior * parentSqrt / (1 + c.N);
                        if (ucb > bestUcb) { bestUcb = ucb; bestChild = c; }
                    }
                    node = bestChild;
                    board.MakeMove(node.Move, false);
                }

                float value;

                // 2. Evaluate
                if (node.IsTerminal)
                {
                    value = node.TerminalValue;
                }
                else if (board.currentGameState.fiftyMoveCounter >= 100 || board.IsRepeatedPosition())
                {
                    value = 0f;
                    node.IsTerminal = true;
                    node.TerminalValue = 0f;
                    node.Children = Array.Empty<MctsNode>();
                }
                else
                {
                    moves.Clear();
                    _mg.GenerateMoves(board, moves, true);
                    int count = 0; while (count < moves.Length && !moves[count].IsNull) count++;

                    if (count == 0)
                    {
                        value = board.IsInCheck() ? -1f : 0f;
                        node.IsTerminal = true;
                        node.TerminalValue = value;
                        node.Children = Array.Empty<MctsNode>();
                    }
                    else
                    {
                        Array.Clear(flatBuffer, 0, flatBuffer.Length);
                        FillPlane(board.pieceBitboards[PieceHelper.Pawn | PieceHelper.White], flatBuffer, 0 * 64);
                        FillPlane(board.pieceBitboards[PieceHelper.Knight | PieceHelper.White], flatBuffer, 1 * 64);
                        FillPlane(board.pieceBitboards[PieceHelper.Bishop | PieceHelper.White], flatBuffer, 2 * 64);
                        FillPlane(board.pieceBitboards[PieceHelper.Rook | PieceHelper.White], flatBuffer, 3 * 64);
                        FillPlane(board.pieceBitboards[PieceHelper.Queen | PieceHelper.White], flatBuffer, 4 * 64);
                        FillPlane(board.pieceBitboards[PieceHelper.King | PieceHelper.White], flatBuffer, 5 * 64);
                        FillPlane(board.pieceBitboards[PieceHelper.Pawn | PieceHelper.Black], flatBuffer, 6 * 64);
                        FillPlane(board.pieceBitboards[PieceHelper.Knight | PieceHelper.Black], flatBuffer, 7 * 64);
                        FillPlane(board.pieceBitboards[PieceHelper.Bishop | PieceHelper.Black], flatBuffer, 8 * 64);
                        FillPlane(board.pieceBitboards[PieceHelper.Rook | PieceHelper.Black], flatBuffer, 9 * 64);
                        FillPlane(board.pieceBitboards[PieceHelper.Queen | PieceHelper.Black], flatBuffer, 10 * 64);
                        FillPlane(board.pieceBitboards[PieceHelper.King | PieceHelper.Black], flatBuffer, 11 * 64);
                        if (board.IsWhiteToMove) for (int sq = 0; sq < 64; sq++) flatBuffer[12 * 64 + sq] = 1f;

                        float[] policyFlat;
                        
                        using (var d = torch.NewDisposeScope())
                        {
                            using var _ = torch.no_grad();
                            // W UCI przetwarzamy 1 pozycję naraz (Batch Size = 1)
                            using var input = torch.tensor(flatBuffer).reshape(1, 17, 8, 8).to(_device);
                            var (policyTensor, valueTensor) = _net.forward(input);
                            
                            using var policySoftmax = policyTensor.softmax(1).cpu();
                            using var valueCpu = valueTensor.reshape(-1).cpu();
                            
                            policyFlat = policySoftmax.data<float>().ToArray();
                            value = valueCpu.data<float>().ToArray()[0];
                        }

                        node.Children = new MctsNode[count];
                        for (int j = 0; j < count; j++)
                        {
                            var m = moves[j];
                            int idx = MoveEncoder.MoveToIndex(m, board.IsWhiteToMove);
                            float prior = idx < MoveEncoder.PolicySize ? policyFlat[idx] : 1f / count;
                            node.Children[j] = new MctsNode(m, node, prior);
                        }
                    }
                }

                // 3. Backpropagate
                var current = node;
                while (current != null)
                {
                    current.N++;
                    value = -value;
                    current.W += value;
                    if (!current.Move.IsNull) board.UndoMove(current.Move, false);
                    current = current.Parent;
                }
            }

            if (root.Children == null || root.Children.Length == 0) return Move.NullMove;

            int bestN = -1;
            MctsNode overallBest = null;
            foreach (var c in root.Children) 
            { 
                if (c.N > bestN) { bestN = c.N; overallBest = c; } 
            }
            return overallBest?.Move ?? Move.NullMove;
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
    }
}