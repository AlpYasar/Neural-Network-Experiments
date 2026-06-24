using UnityEngine;

// Benchmark tool: compares CPU vs GPU training throughput for the same network config.
//
// Usage (in Play mode):
//   1. Attach this MonoBehaviour to any GameObject in a scene that has an ImageLoader.
//   2. Set hyperParameters to match the network you want to test.
//   3. Right-click the component header → "Run Benchmark", or call RunBenchmark() from code.
//
// Results are logged to the Console and stored in LastResult for inspection.
public class NNBenchmark : MonoBehaviour
{
    [Header("Benchmark config")]
    public int numBatches  = 100;
    public HyperParameters hyperParameters;

    [Header("GPU (optional — auto-loaded from Resources if blank)")]
    public ComputeShader neuralNetworkCompute;

    [Header("Last result (read-only)")]
    public BenchmarkResult lastResult;

    DataPoint[] trainingData;
    bool dataReady;

    // ─── Unity lifecycle ──────────────────────────────────────────────────────

    void Start()
    {
        LoadData();
    }

    // ─── Public API ───────────────────────────────────────────────────────────

    [ContextMenu("Run Benchmark")]
    public BenchmarkResult RunBenchmark()
    {
        if (!dataReady)
        {
            Debug.LogWarning("[NNBenchmark] Data not ready. Make sure an ImageLoader is in the scene.");
            return default;
        }

        var result         = new BenchmarkResult();
        result.numBatches  = numBatches;
        result.batchSize   = hyperParameters.minibatchSize;
        result.networkDesc = string.Join("→", hyperParameters.layerSizes);

        // ── CPU ───────────────────────────────────────────────────────────────
        result.cpuTotalMs    = RunCPUBenchmark();
        int actualBatches    = Mathf.Min(trainingData.Length / hyperParameters.minibatchSize, numBatches);
        result.cpuMsPerBatch = actualBatches > 0 ? result.cpuTotalMs / actualBatches : 0;

        // ── GPU ───────────────────────────────────────────────────────────────
        if (SystemInfo.supportsComputeShaders)
        {
            result.gpuTotalMs    = RunGPUBenchmark();
            result.gpuMsPerBatch = actualBatches > 0 ? result.gpuTotalMs / actualBatches : 0;
        }
        else
        {
            Debug.LogWarning("[NNBenchmark] Compute shaders not supported — skipping GPU benchmark.");
            result.gpuTotalMs    = -1;
            result.gpuMsPerBatch = -1;
        }

        result.Log();
        lastResult = result;
        return result;
    }

    // ─── Private helpers ──────────────────────────────────────────────────────

    void LoadData()
    {
        var loader = FindObjectOfType<ImageLoader>();
        if (loader == null)
        {
            Debug.LogWarning("[NNBenchmark] No ImageLoader found in scene.");
            return;
        }

        var all   = loader.GetAllData();
        int count = (int)(all.Length * 0.8f);
        trainingData = new DataPoint[count];
        System.Array.Copy(all, trainingData, count);
        dataReady = true;
    }

    float RunCPUBenchmark()
    {
        var net = new NeuralNetwork(hyperParameters.layerSizes);
        net.SetActivationFunction(
            Activation.GetActivationFromType(hyperParameters.activationType),
            Activation.GetActivationFromType(hyperParameters.outputActivationType));
        net.SetCostFunction(Cost.GetCostFromType(hyperParameters.costType));

        var batches = DataSetHelper.CreateMiniBatches(
            trainingData, hyperParameters.minibatchSize, shuffle: false);
        int n = Mathf.Min(batches.Length, numBatches);

        var sw = System.Diagnostics.Stopwatch.StartNew();
        for (int b = 0; b < n; b++)
            net.Learn(batches[b].data,
                hyperParameters.initialLearningRate,
                hyperParameters.regularization,
                hyperParameters.momentum);
        sw.Stop();

        return (float)sw.Elapsed.TotalMilliseconds;
    }

    float RunGPUBenchmark()
    {
        var compute = neuralNetworkCompute != null
            ? neuralNetworkCompute
            : Resources.Load<ComputeShader>("NeuralNetworkGPU");

        if (compute == null)
        {
            Debug.LogError("[NNBenchmark] NeuralNetworkGPU.compute not found.");
            return -1;
        }

        using (var gpuNet = new GPUNeuralNetwork(
            compute,
            hyperParameters.layerSizes,
            hyperParameters.activationType,
            hyperParameters.outputActivationType,
            hyperParameters.costType))
        {
            return gpuNet.BenchmarkBatches(
                trainingData,
                hyperParameters.minibatchSize,
                numBatches,
                (float)hyperParameters.initialLearningRate,
                (float)hyperParameters.regularization,
                (float)hyperParameters.momentum);
        }
    }
}

[System.Serializable]
public struct BenchmarkResult
{
    public string networkDesc;
    public int    numBatches;
    public int    batchSize;
    public float  cpuTotalMs;
    public float  cpuMsPerBatch;
    public float  gpuTotalMs;
    public float  gpuMsPerBatch;

    public float Speedup => (gpuTotalMs > 0) ? cpuTotalMs / gpuTotalMs : 0;

    public void Log()
    {
        Debug.Log(
            $"[Benchmark]  Network: {networkDesc}  |  {numBatches} batches × {batchSize} samples\n" +
            $"  CPU  →  {cpuTotalMs,8:F1} ms total  |  {cpuMsPerBatch,6:F2} ms / batch\n" +
            $"  GPU  →  {gpuTotalMs,8:F1} ms total  |  {gpuMsPerBatch,6:F2} ms / batch\n" +
            $"  Speedup: {Speedup:F2}×  (GPU over CPU)"
        );
    }
}
