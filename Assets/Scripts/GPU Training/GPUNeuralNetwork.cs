using System;
using UnityEngine;

// GPU-accelerated feedforward neural network using Unity Compute Shaders.
// Precision: float32 (GPU native). The CPU NeuralNetwork uses float64 (double).
public class GPUNeuralNetwork : IDisposable
{
    public readonly int[] layerSizes;

    // ─── Activation / Cost type integer IDs (must match NeuralNetworkGPU.compute defines) ───
    public const int ACT_SIGMOID = 0;
    public const int ACT_TANH    = 1;
    public const int ACT_RELU    = 2;
    public const int ACT_SILU    = 3;
    public const int ACT_SOFTMAX = 4;

    public const int COST_MSE = 0;
    public const int COST_CE  = 1;

    // ─── Compute shader & kernel handles ─────────────────────────────────────
    readonly ComputeShader cs;
    int kernelForward, kernelSoftmax;
    int kernelBackpropOut, kernelBackpropHidden;
    int kernelAccumGrad, kernelApplyGrad;

    // ─── Static buffers — allocated once per network ──────────────────────────
    ComputeBuffer[] weightBuffers;
    ComputeBuffer[] biasBuffers;
    ComputeBuffer[] costGradWBuffers;
    ComputeBuffer[] costGradBBuffers;
    ComputeBuffer[] weightVelBuffers;
    ComputeBuffer[] biasVelBuffers;

    int[] layerActivationTypes;
    int costTypeInt;

    // ─── Dynamic buffers — reallocated when batch size changes ────────────────
    ComputeBuffer[] weightedInputBuffers;
    ComputeBuffer[] activationBuffers;
    ComputeBuffer[] nodeValueBuffers;
    ComputeBuffer batchInputBuffer;
    ComputeBuffer expectedOutputBuffer;
    int currentBatchSize;

    int NumLayers => layerSizes.Length - 1;

    // ─── Construction ─────────────────────────────────────────────────────────

    public GPUNeuralNetwork(
        ComputeShader computeShader,
        int[] layerSizes,
        Activation.ActivationType hiddenActivation,
        Activation.ActivationType outputActivation,
        Cost.CostType costType)
    {
        this.cs         = computeShader;
        this.layerSizes = layerSizes;

        kernelForward        = cs.FindKernel("ForwardLayer");
        kernelSoftmax        = cs.FindKernel("ApplySoftmax");
        kernelBackpropOut    = cs.FindKernel("BackpropOutputLayer");
        kernelBackpropHidden = cs.FindKernel("BackpropHiddenLayer");
        kernelAccumGrad      = cs.FindKernel("AccumulateGradients");
        kernelApplyGrad      = cs.FindKernel("ApplyGradients");

        layerActivationTypes = new int[NumLayers];
        for (int i = 0; i < NumLayers - 1; i++)
            layerActivationTypes[i] = ToGPUActivationType(hiddenActivation);
        layerActivationTypes[NumLayers - 1] = ToGPUActivationType(outputActivation);

        costTypeInt = (costType == Cost.CostType.CrossEntropy) ? COST_CE : COST_MSE;

        AllocateStaticBuffers();
        InitializeWeights();
    }

    // ─── Buffer allocation ────────────────────────────────────────────────────

    void AllocateStaticBuffers()
    {
        int n = NumLayers;
        weightBuffers    = new ComputeBuffer[n];
        biasBuffers      = new ComputeBuffer[n];
        costGradWBuffers = new ComputeBuffer[n];
        costGradBBuffers = new ComputeBuffer[n];
        weightVelBuffers = new ComputeBuffer[n];
        biasVelBuffers   = new ComputeBuffer[n];

        for (int i = 0; i < n; i++)
        {
            int numIn  = layerSizes[i];
            int numOut = layerSizes[i + 1];
            int nW     = numIn * numOut;

            weightBuffers[i]    = new ComputeBuffer(nW,    sizeof(float));
            biasBuffers[i]      = new ComputeBuffer(numOut, sizeof(float));
            costGradWBuffers[i] = new ComputeBuffer(nW,    sizeof(float));
            costGradBBuffers[i] = new ComputeBuffer(numOut, sizeof(float));
            weightVelBuffers[i] = new ComputeBuffer(nW,    sizeof(float));
            biasVelBuffers[i]   = new ComputeBuffer(numOut, sizeof(float));

            ZeroBuffer(costGradWBuffers[i], nW);
            ZeroBuffer(costGradBBuffers[i], numOut);
            ZeroBuffer(weightVelBuffers[i], nW);
            ZeroBuffer(biasVelBuffers[i],   numOut);
        }
    }

    void AllocateBatchBuffers(int batchSize)
    {
        ReleaseBatchBuffers();

        int n = NumLayers;
        weightedInputBuffers = new ComputeBuffer[n];
        activationBuffers    = new ComputeBuffer[n];
        nodeValueBuffers     = new ComputeBuffer[n];

        for (int i = 0; i < n; i++)
        {
            int size = batchSize * layerSizes[i + 1];
            weightedInputBuffers[i] = new ComputeBuffer(size, sizeof(float));
            activationBuffers[i]    = new ComputeBuffer(size, sizeof(float));
            nodeValueBuffers[i]     = new ComputeBuffer(size, sizeof(float));
        }

        batchInputBuffer     = new ComputeBuffer(batchSize * layerSizes[0],         sizeof(float));
        expectedOutputBuffer = new ComputeBuffer(batchSize * layerSizes[NumLayers], sizeof(float));
        currentBatchSize     = batchSize;
    }

    void ReleaseBatchBuffers()
    {
        if (weightedInputBuffers != null)
        {
            for (int i = 0; i < NumLayers; i++)
            {
                weightedInputBuffers[i]?.Release();
                activationBuffers[i]?.Release();
                nodeValueBuffers[i]?.Release();
            }
        }
        batchInputBuffer?.Release();
        expectedOutputBuffer?.Release();
        weightedInputBuffers = null;
        activationBuffers    = null;
        nodeValueBuffers     = null;
    }

    static void ZeroBuffer(ComputeBuffer buf, int count)
    {
        buf.SetData(new float[count]);
    }

    // ─── Weight initialization (He initialization) ────────────────────────────

    void InitializeWeights()
    {
        var rng = new System.Random();
        for (int i = 0; i < NumLayers; i++)
        {
            int numIn  = layerSizes[i];
            int numOut = layerSizes[i + 1];
            float stdDev = Mathf.Sqrt(2f / numIn);

            float[] w = new float[numIn * numOut];
            for (int j = 0; j < w.Length; j++)
                w[j] = (float)(SampleGaussian(rng) * stdDev);
            weightBuffers[i].SetData(w);
            biasBuffers[i].SetData(new float[numOut]);
        }
    }

    // Copy weights from a CPU NeuralNetwork (e.g. to start both from identical weights).
    public void CopyWeightsFrom(NeuralNetwork cpuNetwork)
    {
        for (int i = 0; i < NumLayers; i++)
        {
            var layer = cpuNetwork.layers[i];
            float[] w = new float[layer.weights.Length];
            float[] b = new float[layer.biases.Length];
            for (int j = 0; j < w.Length; j++) w[j] = (float)layer.weights[j];
            for (int j = 0; j < b.Length; j++) b[j] = (float)layer.biases[j];
            weightBuffers[i].SetData(w);
            biasBuffers[i].SetData(b);
        }
    }

    // Download GPU weights into an existing CPU NeuralNetwork (e.g. for evaluation/saving).
    public void CopyWeightsToCPUNetwork(NeuralNetwork cpuNetwork)
    {
        for (int i = 0; i < NumLayers; i++)
        {
            var layer = cpuNetwork.layers[i];
            float[] w = new float[layer.weights.Length];
            float[] b = new float[layer.biases.Length];
            weightBuffers[i].GetData(w);
            biasBuffers[i].GetData(b);
            for (int j = 0; j < w.Length; j++) layer.weights[j] = w[j];
            for (int j = 0; j < b.Length; j++) layer.biases[j] = b[j];
        }
    }

    // ─── Training ─────────────────────────────────────────────────────────────

    public void Learn(DataPoint[] batch, float learnRate, float regularization, float momentum)
    {
        int batchSize = batch.Length;
        if (currentBatchSize != batchSize)
            AllocateBatchBuffers(batchSize);

        UploadBatch(batch, batchSize);
        Forward(batchSize);
        Backward(batchSize, learnRate, regularization, momentum);
    }

    void UploadBatch(DataPoint[] batch, int batchSize)
    {
        int numIn  = layerSizes[0];
        int numOut = layerSizes[NumLayers];

        float[] inputs   = new float[batchSize * numIn];
        float[] expected = new float[batchSize * numOut];

        for (int s = 0; s < batchSize; s++)
        {
            for (int j = 0; j < numIn;  j++) inputs  [s * numIn  + j] = (float)batch[s].inputs[j];
            for (int j = 0; j < numOut; j++) expected[s * numOut + j] = (float)batch[s].expectedOutputs[j];
        }

        batchInputBuffer.SetData(inputs);
        expectedOutputBuffer.SetData(expected);
    }

    void Forward(int batchSize)
    {
        for (int i = 0; i < NumLayers; i++)
        {
            int numIn  = layerSizes[i];
            int numOut = layerSizes[i + 1];
            ComputeBuffer inputBuf = (i == 0) ? batchInputBuffer : activationBuffers[i - 1];

            cs.SetBuffer(kernelForward, "_Inputs",         inputBuf);
            cs.SetBuffer(kernelForward, "_Weights",        weightBuffers[i]);
            cs.SetBuffer(kernelForward, "_Biases",         biasBuffers[i]);
            cs.SetBuffer(kernelForward, "_WeightedInputs", weightedInputBuffers[i]);
            cs.SetBuffer(kernelForward, "_Activations",    activationBuffers[i]);
            cs.SetInt("_NumIn",          numIn);
            cs.SetInt("_NumOut",         numOut);
            cs.SetInt("_BatchSize",      batchSize);
            cs.SetInt("_ActivationType", layerActivationTypes[i]);
            cs.Dispatch(kernelForward,
                Mathf.CeilToInt(batchSize / 8f),
                Mathf.CeilToInt(numOut    / 8f), 1);

            if (layerActivationTypes[i] == ACT_SOFTMAX)
            {
                cs.SetBuffer(kernelSoftmax, "_WeightedInputs", weightedInputBuffers[i]);
                cs.SetBuffer(kernelSoftmax, "_Activations",    activationBuffers[i]);
                cs.SetInt("_NumOut",    numOut);
                cs.SetInt("_BatchSize", batchSize);
                cs.Dispatch(kernelSoftmax, Mathf.CeilToInt(batchSize / 64f), 1, 1);
            }
        }
    }

    void Backward(int batchSize, float learnRate, float regularization, float momentum)
    {
        int outIdx = NumLayers - 1;
        int numOut = layerSizes[outIdx + 1];

        // Output layer node values
        cs.SetBuffer(kernelBackpropOut, "_Activations",     activationBuffers[outIdx]);
        cs.SetBuffer(kernelBackpropOut, "_WeightedInputs",  weightedInputBuffers[outIdx]);
        cs.SetBuffer(kernelBackpropOut, "_ExpectedOutputs", expectedOutputBuffer);
        cs.SetBuffer(kernelBackpropOut, "_NodeValues",      nodeValueBuffers[outIdx]);
        cs.SetInt("_NumOut",         numOut);
        cs.SetInt("_BatchSize",      batchSize);
        cs.SetInt("_ActivationType", layerActivationTypes[outIdx]);
        cs.SetInt("_CostType",       costTypeInt);
        cs.Dispatch(kernelBackpropOut,
            Mathf.CeilToInt(batchSize / 8f),
            Mathf.CeilToInt(numOut    / 8f), 1);

        // Sweep from output to input: accumulate gradients then compute hidden node values
        for (int i = outIdx; i >= 0; i--)
        {
            int nIn  = layerSizes[i];
            int nOut = layerSizes[i + 1];
            ComputeBuffer inputBuf = (i == 0) ? batchInputBuffer : activationBuffers[i - 1];

            cs.SetBuffer(kernelAccumGrad, "_Inputs",        inputBuf);
            cs.SetBuffer(kernelAccumGrad, "_NodeValues",    nodeValueBuffers[i]);
            cs.SetBuffer(kernelAccumGrad, "_CostGradientW", costGradWBuffers[i]);
            cs.SetBuffer(kernelAccumGrad, "_CostGradientB", costGradBBuffers[i]);
            cs.SetInt("_NumIn",    nIn);
            cs.SetInt("_NumOut",   nOut);
            cs.SetInt("_BatchSize",batchSize);
            cs.Dispatch(kernelAccumGrad,
                Mathf.CeilToInt(nIn  / 8f),
                Mathf.CeilToInt(nOut / 8f), 1);

            if (i > 0)
            {
                int prevNumOut = layerSizes[i]; // this layer's numIn = previous layer's numOut

                cs.SetBuffer(kernelBackpropHidden, "_WeightedInputs", weightedInputBuffers[i - 1]);
                cs.SetBuffer(kernelBackpropHidden, "_Activations",    activationBuffers[i - 1]);
                cs.SetBuffer(kernelBackpropHidden, "_NextWeights",    weightBuffers[i]);
                cs.SetBuffer(kernelBackpropHidden, "_NextNodeValues", nodeValueBuffers[i]);
                cs.SetBuffer(kernelBackpropHidden, "_NodeValues",     nodeValueBuffers[i - 1]);
                cs.SetInt("_NumOut",         prevNumOut);
                cs.SetInt("_NumNext",        nOut);
                cs.SetInt("_BatchSize",      batchSize);
                cs.SetInt("_ActivationType", layerActivationTypes[i - 1]);
                cs.Dispatch(kernelBackpropHidden,
                    Mathf.CeilToInt(batchSize   / 8f),
                    Mathf.CeilToInt(prevNumOut  / 8f), 1);
            }
        }

        // Apply gradients
        for (int i = 0; i < NumLayers; i++)
        {
            int nIn  = layerSizes[i];
            int nOut = layerSizes[i + 1];

            cs.SetBuffer(kernelApplyGrad, "_Weights",          weightBuffers[i]);
            cs.SetBuffer(kernelApplyGrad, "_Biases",           biasBuffers[i]);
            cs.SetBuffer(kernelApplyGrad, "_CostGradientW",    costGradWBuffers[i]);
            cs.SetBuffer(kernelApplyGrad, "_CostGradientB",    costGradBBuffers[i]);
            cs.SetBuffer(kernelApplyGrad, "_WeightVelocities", weightVelBuffers[i]);
            cs.SetBuffer(kernelApplyGrad, "_BiasVelocities",   biasVelBuffers[i]);
            cs.SetInt("_NumIn",          nIn);
            cs.SetInt("_NumOut",         nOut);
            cs.SetInt("_BatchSize",      batchSize);
            cs.SetFloat("_LearnRate",    learnRate);
            cs.SetFloat("_Regularization", regularization);
            cs.SetFloat("_Momentum",     momentum);
            cs.Dispatch(kernelApplyGrad,
                Mathf.CeilToInt(Mathf.Max(nIn * nOut, nOut) / 64f), 1, 1);
        }
    }

    // ─── Inference ────────────────────────────────────────────────────────────

    // Classifies a single input synchronously (CPU-GPU sync via GetData).
    public (int predictedClass, float[] outputs) Classify(double[] inputs)
    {
        if (currentBatchSize != 1)
            AllocateBatchBuffers(1);

        float[] inputF = new float[inputs.Length];
        for (int i = 0; i < inputs.Length; i++) inputF[i] = (float)inputs[i];
        batchInputBuffer.SetData(inputF);

        for (int i = 0; i < NumLayers; i++)
        {
            int numIn  = layerSizes[i];
            int numOut = layerSizes[i + 1];
            ComputeBuffer inputBuf = (i == 0) ? batchInputBuffer : activationBuffers[i - 1];

            cs.SetBuffer(kernelForward, "_Inputs",         inputBuf);
            cs.SetBuffer(kernelForward, "_Weights",        weightBuffers[i]);
            cs.SetBuffer(kernelForward, "_Biases",         biasBuffers[i]);
            cs.SetBuffer(kernelForward, "_WeightedInputs", weightedInputBuffers[i]);
            cs.SetBuffer(kernelForward, "_Activations",    activationBuffers[i]);
            cs.SetInt("_NumIn",          numIn);
            cs.SetInt("_NumOut",         numOut);
            cs.SetInt("_BatchSize",      1);
            cs.SetInt("_ActivationType", layerActivationTypes[i]);
            cs.Dispatch(kernelForward, 1, Mathf.CeilToInt(numOut / 8f), 1);

            if (layerActivationTypes[i] == ACT_SOFTMAX)
            {
                cs.SetBuffer(kernelSoftmax, "_WeightedInputs", weightedInputBuffers[i]);
                cs.SetBuffer(kernelSoftmax, "_Activations",    activationBuffers[i]);
                cs.SetInt("_NumOut", numOut); cs.SetInt("_BatchSize", 1);
                cs.Dispatch(kernelSoftmax, 1, 1, 1);
            }
        }

        int outputSize = layerSizes[NumLayers];
        float[] output = new float[outputSize];
        activationBuffers[NumLayers - 1].GetData(output); // GPU sync point

        int maxIdx = 0;
        for (int i = 1; i < outputSize; i++)
            if (output[i] > output[maxIdx]) maxIdx = i;

        return (maxIdx, output);
    }

    // ─── Benchmark ────────────────────────────────────────────────────────────

    // Runs numBatches training iterations and returns wall-clock time in milliseconds.
    // GetData() at the end forces GPU-CPU sync so the stopwatch captures real GPU time.
    public float BenchmarkBatches(
        DataPoint[] data, int batchSize, int numBatches,
        float learnRate, float regularization, float momentum)
    {
        var batches  = DataSetHelper.CreateMiniBatches(data, batchSize, shuffle: false);
        int n        = Mathf.Min(batches.Length, numBatches);

        var sw = System.Diagnostics.Stopwatch.StartNew();
        for (int b = 0; b < n; b++)
            Learn(batches[b].data, learnRate, regularization, momentum);

        // Stall until GPU finishes
        float[] sync = new float[1];
        weightBuffers[0].GetData(sync, 0, 0, 1);
        sw.Stop();

        return (float)sw.Elapsed.TotalMilliseconds;
    }

    // ─── Disposal ─────────────────────────────────────────────────────────────

    public void Dispose()
    {
        for (int i = 0; i < NumLayers; i++)
        {
            weightBuffers[i]?.Release();
            biasBuffers[i]?.Release();
            costGradWBuffers[i]?.Release();
            costGradBBuffers[i]?.Release();
            weightVelBuffers[i]?.Release();
            biasVelBuffers[i]?.Release();
        }
        ReleaseBatchBuffers();
    }

    // ─── Utilities ────────────────────────────────────────────────────────────

    static int ToGPUActivationType(Activation.ActivationType t)
    {
        switch (t)
        {
            case Activation.ActivationType.Sigmoid: return ACT_SIGMOID;
            case Activation.ActivationType.TanH:    return ACT_TANH;
            case Activation.ActivationType.ReLU:    return ACT_RELU;
            case Activation.ActivationType.SiLU:    return ACT_SILU;
            case Activation.ActivationType.Softmax: return ACT_SOFTMAX;
            default:                                return ACT_SIGMOID;
        }
    }

    static double SampleGaussian(System.Random rng)
    {
        double u1 = 1 - rng.NextDouble();
        double u2 = 1 - rng.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }
}
