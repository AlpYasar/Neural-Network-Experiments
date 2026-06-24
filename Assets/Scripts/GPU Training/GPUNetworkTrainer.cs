using UnityEngine;

// GPU-accelerated trainer. Mirrors NetworkTrainer.cs but dispatches compute shaders
// instead of running CPU-side backprop. Attach to a GameObject alongside an ImageLoader.
//
// The compute shader (NeuralNetworkGPU.compute) is loaded automatically from Resources.
// If you prefer an explicit Inspector reference, assign it to the neuralNetworkCompute field.
public class GPUNetworkTrainer : MonoBehaviour
{
    public event System.Action<int> onEpochComplete;
    public event System.Action onTrainingStarted;

    [Header("GPU")]
    public ComputeShader neuralNetworkCompute;

    [Header("Training")]
    public string networkSaveName = "TestNetwork_GPU";
    [Range(0, 1)] public float trainingSplit = 0.8f;
    public HyperParameters hyperParameters;

    [Space]
    public TrainingSessionInfo sessionInfo;

    ImageLoader imageLoader;
    DataPoint[] allData;
    DataPoint[] trainingData;
    DataPoint[] validationData;
    Batch[] trainingBatches;

    public GPUNeuralNetwork gpuNetwork { get; private set; }

    bool trainingActive;
    int  batchIndex;
    int  epochCount;
    double currentLearnRate;
    bool hasLoaded;

    // ─── Unity Lifecycle ──────────────────────────────────────────────────────

    void Start()
    {
        if (!SystemInfo.supportsComputeShaders)
        {
            Debug.LogError("[GPUNetworkTrainer] Compute shaders are not supported on this platform.");
            return;
        }

        if (neuralNetworkCompute == null)
        {
            neuralNetworkCompute = Resources.Load<ComputeShader>("NeuralNetworkGPU");
            if (neuralNetworkCompute == null)
            {
                Debug.LogError("[GPUNetworkTrainer] NeuralNetworkGPU.compute not found in any Resources folder.");
                return;
            }
        }

        StartTrainingSession();
    }

    void Update()
    {
        if (trainingActive)
            RunBatch();
    }

    void OnDestroy()
    {
        gpuNetwork?.Dispose();
    }

    // ─── Public API ───────────────────────────────────────────────────────────

    public void StartTrainingSession()
    {
        if (!hasLoaded) LoadData();

        gpuNetwork?.Dispose();
        gpuNetwork = new GPUNeuralNetwork(
            neuralNetworkCompute,
            hyperParameters.layerSizes,
            hyperParameters.activationType,
            hyperParameters.outputActivationType,
            hyperParameters.costType);

        sessionInfo      = new TrainingSessionInfo(trainingBatches.Length);
        currentLearnRate = hyperParameters.initialLearningRate;
        batchIndex       = 0;
        epochCount       = 0;
        trainingActive   = true;

        sessionInfo.StartTimer();
        onTrainingStarted?.Invoke();
    }

    // Evaluate accuracy by downloading GPU weights into a temporary CPU network.
    public EvaluationData Evaluate(bool useValidationSet = true)
    {
        DataPoint[] data = useValidationSet ? validationData : trainingData;

        var cpuNet = new NeuralNetwork(hyperParameters.layerSizes);
        cpuNet.SetActivationFunction(
            Activation.GetActivationFromType(hyperParameters.activationType),
            Activation.GetActivationFromType(hyperParameters.outputActivationType));
        cpuNet.SetCostFunction(Cost.GetCostFromType(hyperParameters.costType));

        gpuNetwork.CopyWeightsToCPUNetwork(cpuNet);
        return NetworkEvaluator.Evaluate(cpuNet, data);
    }

    public void Save()
    {
        var cpuNet = new NeuralNetwork(hyperParameters.layerSizes);
        gpuNetwork.CopyWeightsToCPUNetwork(cpuNet);
        string path = System.IO.Path.Combine(
            System.IO.Directory.GetCurrentDirectory(), "Assets", networkSaveName + ".json");
        NetworkSaveData.SaveToFile(cpuNet, path);
        Debug.Log("[GPUNetworkTrainer] Saved to: " + path);
    }

    // Synchronous benchmark: run numBatches and return elapsed time in milliseconds.
    public float BenchmarkBatches(int numBatches)
    {
        if (!hasLoaded)
        {
            Debug.LogWarning("[GPUNetworkTrainer] Data not loaded yet.");
            return 0f;
        }
        return gpuNetwork.BenchmarkBatches(
            trainingData,
            hyperParameters.minibatchSize,
            numBatches,
            (float)hyperParameters.initialLearningRate,
            (float)hyperParameters.regularization,
            (float)hyperParameters.momentum);
    }

    // ─── Private ──────────────────────────────────────────────────────────────

    void LoadData()
    {
        imageLoader = FindObjectOfType<ImageLoader>();
        allData     = imageLoader.GetAllData();
        (trainingData, validationData) = DataSetHelper.SplitData(allData, trainingSplit);
        trainingBatches = DataSetHelper.CreateMiniBatches(trainingData, hyperParameters.minibatchSize);
        hasLoaded = true;
    }

    void RunBatch()
    {
        gpuNetwork.Learn(
            trainingBatches[batchIndex].data,
            (float)currentLearnRate,
            (float)hyperParameters.regularization,
            (float)hyperParameters.momentum);

        sessionInfo.BatchCompleted();
        sessionInfo.currentLearnRate = currentLearnRate;
        batchIndex++;

        if (batchIndex >= trainingBatches.Length)
            EpochCompleted();
    }

    void EpochCompleted()
    {
        onEpochComplete?.Invoke(epochCount);
        batchIndex = 0;
        epochCount++;
        DataSetHelper.ShuffleBatches(trainingBatches);
        currentLearnRate = (1.0 / (1.0 + hyperParameters.learnRateDecay * epochCount))
                           * hyperParameters.initialLearningRate;
    }
}
