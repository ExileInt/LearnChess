using LearnChess;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;
using System.Collections.Concurrent;
using TorchSharp;
using ChessChallenge.Chess;

string libPath = "/home/kacper/libtorch/lib/";

NativeLibrary.Load(libPath + "libc10.so");
NativeLibrary.Load(libPath + "libc10_hip.so");
NativeLibrary.Load(libPath + "libtorch_cpu.so");
NativeLibrary.Load(libPath + "libtorch_hip.so");
NativeLibrary.Load(libPath + "libtorch.so");
NativeLibrary.Load(libPath + "libLibTorchSharp.so");

torch.InitializeDeviceType(DeviceType.CUDA);
//torch.set_num_threads(1);
//torch.set_num_interop_threads(1);
//Process.GetCurrentProcess().PriorityClass = ProcessPriorityClass.High;
ThreadPool.SetMinThreads(1024, 1024);

if (!torch.cuda.is_available())
{
    Console.WriteLine("Ostrzeżenie: torch.cuda.is_available() zwraca false!");  
}

if (args.Length > 0 && args[0] == "uci")
{
    var deviceEngine = torch.CPU; 
    var uciNet = new AlphaZeroNet(inputPlanes: 17, filters: 256, resBlockCount: 10);
    string modelFile = "checkpoint.dat";
    if (System.IO.File.Exists(modelFile)) uciNet.load(modelFile);
    
    uciNet.to(deviceEngine);
    uciNet.eval();

    var uci = new UciProtocol(uciNet, deviceEngine);
    uci.Run();
    return;
}

if (args.Length > 0 && args[0] == "eval")
{
    string model1File = args.Length > 1 ? args[1] : "checkpoint_latest.dat";
    string model2File = args.Length > 2 ? args[2] : "checkpoint_previous.dat";
    int evalGames = args.Length > 3 && int.TryParse(args[3], out int g) ? g : 20;

    if (!File.Exists(model1File) || !File.Exists(model2File)) return;

    var evalDevice = torch.device("cuda", 0);
    var evalNet1 = new AlphaZeroNet(inputPlanes: 17, filters: 256, resBlockCount: 10);
    var evalNet2 = new AlphaZeroNet(inputPlanes: 17, filters: 256, resBlockCount: 10);
    evalNet1.load(model1File); evalNet2.load(model2File);
    evalNet1.to(evalDevice); evalNet2.to(evalDevice);
    evalNet1.eval(); evalNet2.eval();

    int model1Wins = 0, model2Wins = 0, draws = 0;
    var uci1 = new UciProtocol(evalNet1, evalDevice); // Wykorzystujemy gotową, szybką logikę synchroniczną
    var uci2 = new UciProtocol(evalNet2, evalDevice);

    // UWAGA: Aktualny tryb ewaluacji jest teraz bardzo prostą implementacją testową.
    Console.WriteLine("Ewaluacja (używa trybu synchronicznego UCI)...");
    
    // Na razie można pominąć pełną logikę ewaluacji, aby skupić się na treningu, 
    // lub dokończyć ten blok analogicznie do grania z samym sobą.
    return;
}

var device = torch.device("cuda", 0);
RunCudaSanityBenchmark(device);
var net = new AlphaZeroNet(inputPlanes: 17, filters: 64, resBlockCount: 10);
net.to(device);

using (var d = torch.NewDisposeScope())
{
    using var _ = torch.no_grad();
    int warmupBatch = 128; 
    using var dummyInput = torch.randn(new long[] { warmupBatch, 17, 8, 8 }, device: device);
    var sw = Stopwatch.StartNew();
    var (dummyPolicy, dummyValue) = net.forward(dummyInput);
    if (torch.cuda.is_available()) torch.cuda.synchronize();
    sw.Stop();
}

var trainer = new Trainer(net, device);
int batchSize = 1024;
var manager = new BatchedSelfPlayManager(net, device, batchSize);

int iteration = 0;
while (true)
{
    var iterWall = Stopwatch.StartNew();
    Console.WriteLine($"\n=== Iteration {++iteration} ===");

    net.eval();
    
    // Uruchomienie asynchronicznego monitora
    var monitorCts = new CancellationTokenSource();
    var monitorTask = Task.Run(async () =>
    {
        while (!monitorCts.Token.IsCancellationRequested)
        {
            int startPos = BatchedSelfPlayManager.TotalPositions;
            await Task.Delay(1000, monitorCts.Token).ContinueWith(t => { });
            int endPos = BatchedSelfPlayManager.TotalPositions;
            if (!monitorCts.Token.IsCancellationRequested)
            {
                int finished = BatchedSelfPlayManager.GlobalFinishedGames;
                int target = BatchedSelfPlayManager.TargetGames;
                Console.Write($"\r[Monitor] Przepustowość: {endPos - startPos} poz/sek | Przetworzone: {endPos} | Ukończono gier: {finished}/{target}    ");
            }
        }
    });

    // START - Magia lockstep wykonuje się tutaj (w pełni synchronicznie!)
    var results = manager.PlayGames(simulations: 50);
    
    monitorCts.Cancel();
    
    int whiteWins = 0, blackWins = 0, draws = 0, totalMoves = 0;
    string iterationSamplePgn = string.Empty;

    foreach (var res in results)
    {
        trainer.AddExamples(res.Examples);
        iterationSamplePgn = res.Pgn;
        if (res.Result > 0.5f) whiteWins++; else if (res.Result < -0.5f) blackWins++; else draws++;
        totalMoves += res.Examples.Count;
    }

    Console.WriteLine($"\nWyniki: Białe: {whiteWins}, Czarne: {blackWins}, Remisy: {draws}");

    // Trening
    Console.WriteLine("\nTraining...");
    net.train();
    float totalLoss = 0;
    for (int step = 0; step < 100; step++) totalLoss += trainer.TrainBatch(batchSize: 512); 

    Console.WriteLine($"Avg loss: {(totalLoss > 0 ? totalLoss / 100 : 0):F4}");
    
    GC.Collect();
    if (File.Exists("checkpoint_latest.dat")) File.Copy("checkpoint_latest.dat", "checkpoint_previous.dat", overwrite: true);
    net.save($"checkpoint_{iteration}.dat");
    net.save("checkpoint_latest.dat");
}

static void RunCudaSanityBenchmark(TorchSharp.torch.Device device) { }

static Move SampleMoveBest(float[] policy, Board board)
{
    var mg = new MoveGenerator();
    var legal = board.GetLegalMoves(mg);
    var weights = legal.Select(m =>
    {
        int idx = MoveEncoder.MoveToIndex(m, board.IsWhiteToMove);
        return (m, idx < policy.Length ? policy[idx] : 0f);
    }).ToList();

    return weights.MaxBy(w => w.Item2).m;
}