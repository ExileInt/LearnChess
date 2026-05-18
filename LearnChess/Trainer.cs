using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Text;
using System.Threading;
using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace LearnChess
{
    public class Trainer
    {
        public readonly record struct TrainingBenchmarkSnapshot(long Steps, long Samples, double TrainSeconds)
        {
            public double StepsPerSecond => TrainSeconds > 0 ? Steps / TrainSeconds : 0;
            public double SamplesPerSecond => TrainSeconds > 0 ? Samples / TrainSeconds : 0;
        }

        private static long _trainSteps;
        private static long _trainSamples;
        private static long _trainTicks;

        private readonly AlphaZeroNet _net;
        private readonly optim.Optimizer _optimizer;
        private readonly Device _device;
        private readonly List<TrainingExample> _replayBuffer = new();
        private const int BufferSize = 500_000;

        private readonly object _lock = new();

        public Trainer(AlphaZeroNet net, Device device)
        {
            _net = net;
            _device = device;
            _optimizer = optim.Adam(_net.parameters(), lr: 1e-3, weight_decay: 1e-4);
        }

        public static void ResetBenchmarkCounters()
        {
            Interlocked.Exchange(ref _trainSteps, 0);
            Interlocked.Exchange(ref _trainSamples, 0);
            Interlocked.Exchange(ref _trainTicks, 0);
        }

        public static TrainingBenchmarkSnapshot GetBenchmarkSnapshot()
        {
            long steps = Interlocked.Read(ref _trainSteps);
            long samples = Interlocked.Read(ref _trainSamples);
            long ticks = Interlocked.Read(ref _trainTicks);
            return new TrainingBenchmarkSnapshot(steps, samples, ticks / (double)Stopwatch.Frequency);
        }

        public void AddExamples(IEnumerable<TrainingExample> examples)
        {
            lock (_lock)
            {
                _replayBuffer.AddRange(examples);
                // Keep only the newest BufferSize entries
                if (_replayBuffer.Count > BufferSize)
                {
                    _replayBuffer.RemoveRange(0, _replayBuffer.Count - BufferSize);
                }
            }
        }
        
        public int GetBufferSize()
        {
            lock (_lock)
            {
                return _replayBuffer.Count;
            }
        }

        public float TrainBatch(int batchSize = 512)
        {
            long startTs = Stopwatch.GetTimestamp();

            List<TrainingExample> batch;
            lock (_lock)
            {
                if (_replayBuffer.Count == 0) return 0f;

                batch = _replayBuffer.OrderBy(_ => Random.Shared.Next()).Take(batchSize).ToList();
            }
            float lossValue;
            var planeData = batch.Select(e => e.Planes).ToArray();
            var policyData = batch.Select(e => e.Policy).ToArray();
            var valueData = batch.Select(e => e.Value).ToArray();
            using (var d = torch.NewDisposeScope())
            {
                // Build tensors
                using var inputTensor = BuildInputTensor(planeData).to(_device);
                using var policyTarget = torch.tensor(Flatten(policyData), device: _device).reshape(batchSize, -1);
                using var valueTarget = torch.tensor(valueData, dtype: torch.float32, device: _device).reshape(-1, 1);

                _optimizer.zero_grad();
                var (policyLogits, valuePred) = _net.forward(inputTensor);

                // Policy loss: cross-entropy with proper disposal
                using (var logSoftmax = policyLogits.log_softmax(1))
                using (var scaled = policyTarget * logSoftmax)
                using (var summed = scaled.sum(1))
                {
                    var policyLoss = -summed.mean();

                    // Value loss: MSE
                    var valueLoss = functional.mse_loss(valuePred, valueTarget);

                    using var loss = policyLoss + valueLoss;
                    loss.backward();
                    _optimizer.step();

                    long elapsedTs = Stopwatch.GetTimestamp() - startTs;
                    Interlocked.Increment(ref _trainSteps);
                    Interlocked.Add(ref _trainSamples, batch.Count);
                    Interlocked.Add(ref _trainTicks, elapsedTs);

                    lossValue = loss.item<float>();
                }

                policyLogits.Dispose();
                valuePred.Dispose();
            }
            return lossValue;
        }

        private Tensor BuildInputTensor(float[][,,] planes)
        {
            // Stack planes into [batch, channels, 8, 8] tensor
            int batch = planes.Length;
            int ch = planes[0].GetLength(0);
            var flat = new float[batch * ch * 64];
            for (int b = 0; b < batch; b++)
            {
                var p = planes[b];
                for (int c = 0; c < ch; c++)
                    for (int r = 0; r < 8; r++)
                        for (int col = 0; col < 8; col++)
                            flat[b * ch * 64 + c * 64 + r * 8 + col] = p[c, r, col];
            }
            return torch.tensor(flat, device: _device).reshape(batch, ch, 8, 8);
        }

        private float[] Flatten(float[][] arr) => arr.SelectMany(x => x).ToArray();
    }

}
