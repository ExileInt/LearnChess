using System;
using System.Collections.Generic;
using System.Linq;
using ChessChallenge.Chess;

namespace LearnChess
{
    public static class MoveEncoder
    {
        public const int PolicySize = 4672;

        public static int MoveToIndex(Move move, bool whiteToMove)
        {
            // Odwracamy perspektywę dla czarnych, aby sieć zawsze widziała ruch "do przodu"
            int from = whiteToMove ? move.StartSquareIndex : 63 - move.StartSquareIndex;
            int to = whiteToMove ? move.TargetSquareIndex : 63 - move.TargetSquareIndex;

            int dr = (to / 8) - (from / 8);
            int dc = (to % 8) - (from % 8);

            int plane = EncodeDirection(dr, dc, move.PromotionPieceType);
            return from * 73 + plane;
        }

        private static int EncodeDirection(int dr, int dc, int promo)
        {
            // Promocje (podstawowe: skoczek, goniec, wieża)
            if (promo != 0 && promo != PieceHelper.Queen)
            {
                int dirIdx = dc + 1;
                int pieceIdx = promo == PieceHelper.Knight ? 0 : (promo == PieceHelper.Bishop ? 1 : 2);
                return 64 + (dirIdx * 3) + pieceIdx;
            }

            // Ruchy skoczka
            if ((Math.Abs(dr) == 2 && Math.Abs(dc) == 1) || (Math.Abs(dr) == 1 && Math.Abs(dc) == 2))
            {
                if (dr == -2 && dc == -1) return 56;
                if (dr == -2 && dc == 1) return 57;
                if (dr == -1 && dc == -2) return 58;
                if (dr == -1 && dc == 2) return 59;
                if (dr == 1 && dc == -2) return 60;
                if (dr == 1 && dc == 2) return 61;
                if (dr == 2 && dc == -1) return 62;
                if (dr == 2 && dc == 1) return 63;
            }

            // Ruchy suwliwe (wieża, goniec, hetman)
            int distance = Math.Max(Math.Abs(dr), Math.Abs(dc));
            int dir = 0;

            if (dr < 0 && dc == 0) dir = 0;
            else if (dr > 0 && dc == 0) dir = 1;
            else if (dr == 0 && dc > 0) dir = 2;
            else if (dr == 0 && dc < 0) dir = 3;
            else if (dr < 0 && dc > 0) dir = 4;
            else if (dr < 0 && dc < 0) dir = 5;
            else if (dr > 0 && dc > 0) dir = 6;
            else if (dr > 0 && dc < 0) dir = 7;

            return (dir * 7) + (distance - 1);
        }
    }

    public static class BoardExtensions
    {
        public static bool IsRepeatedPosition(this Board board)
        {
            int count = 0;
            // Przeszukujemy historię kluczy Zobrista
            foreach (ulong key in board.RepetitionPositionHistory)
            {
                if (key == board.ZobristKey)
                {
                    count++;
                    // Zwracamy true, jeśli pozycja wystąpiła co najmniej 2 razy 
                    // (2, ponieważ obecna pozycja jest zawsze na samym szczycie stosu)
                    if (count >= 2) return true;
                }
            }
            return false;
        }
        public static float[,,] ToInputPlanes(this Board board)
        {
            var planes = new float[17, 8, 8];

            // Bitboardy figur białych i czarnych na odpowiednie warstwy
            void Fill(ulong bits, int p) {
                while (bits != 0) {
                    int sq = System.Numerics.BitOperations.TrailingZeroCount(bits);
                    planes[p, sq / 8, sq % 8] = 1f;
                    bits &= bits - 1;
                }
            }

            Fill(board.pieceBitboards[PieceHelper.Pawn | PieceHelper.White], 0);
            Fill(board.pieceBitboards[PieceHelper.Knight | PieceHelper.White], 1);
            Fill(board.pieceBitboards[PieceHelper.Bishop | PieceHelper.White], 2);
            Fill(board.pieceBitboards[PieceHelper.Rook | PieceHelper.White], 3);
            Fill(board.pieceBitboards[PieceHelper.Queen | PieceHelper.White], 4);
            Fill(board.pieceBitboards[PieceHelper.King | PieceHelper.White], 5);

            Fill(board.pieceBitboards[PieceHelper.Pawn | PieceHelper.Black], 6);
            Fill(board.pieceBitboards[PieceHelper.Knight | PieceHelper.Black], 7);
            Fill(board.pieceBitboards[PieceHelper.Bishop | PieceHelper.Black], 8);
            Fill(board.pieceBitboards[PieceHelper.Rook | PieceHelper.Black], 9);
            Fill(board.pieceBitboards[PieceHelper.Queen | PieceHelper.Black], 10);
            Fill(board.pieceBitboards[PieceHelper.King | PieceHelper.Black], 11);

            // Warstwa czyja kolej
            if (board.IsWhiteToMove)
                for (int i = 0; i < 64; i++) planes[12, i / 8, i % 8] = 1f;

            return planes;
        }

        public static float? GameResult(this Board board, MoveGenerator mg)
        {
            // Szybkie sprawdzenie legalnych ruchów bez alokacji na stercie
            Span<Move> moves = stackalloc Move[256];
            moves.Clear();
            mg.GenerateMoves(board, moves, true);
            
            // Jeśli pierwszy ruch w tablicy jest nullem, to brak legalnych ruchów
            if (moves[0].IsNull) {
                if (board.IsInCheck()) return board.IsWhiteToMove ? -1f : 1f;
                return 0f;
            }

            // Reguła 50 ruchów
            if (board.currentGameState.fiftyMoveCounter >= 100) return 0f;

            return null;
        }

        public static string UciString(this Move move)
        {
            if (move.IsNull) return "0000";
            string files = "abcdefgh";
            int sf = move.StartSquareIndex % 8;
            int sr = move.StartSquareIndex / 8;
            int tf = move.TargetSquareIndex % 8;
            int tr = move.TargetSquareIndex / 8;

            string res = $"{files[sf]}{sr + 1}{files[tf]}{tr + 1}";
            if (move.IsPromotion)
            {
                int p = move.PromotionPieceType;
                if (p == PieceHelper.Queen) res += "q";
                else if (p == PieceHelper.Rook) res += "r";
                else if (p == PieceHelper.Bishop) res += "b";
                else if (p == PieceHelper.Knight) res += "n";
            }
            return res;
        }
        public static Move[] GetLegalMoves(this Board board, MoveGenerator mg)
        {
            // Używamy bufora na stosie, aby nie obciążać procesora alokacjami
            Span<Move> moveSpan = stackalloc Move[256];
            moveSpan.Clear();
            mg.GenerateMoves(board, moveSpan, true);
            
            int count = 0;
            while (count < moveSpan.Length && !moveSpan[count].IsNull) count++;

            return moveSpan.Slice(0, count).ToArray();
        }
    }
}