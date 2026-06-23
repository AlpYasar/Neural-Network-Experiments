using UnityEngine;

// GPU-backed neural network. Mirrors NeuralNetwork.cs but runs the whole training
// pipeline (forward, backprop, gradient calc, weight update) on the GPU via NNCompute.compute.
//
// Notes:
//  - Runs in float32 (GPUs don't do double), so results differ slightly from the CPU version.
//  - Weights are initialized identically to the CPU network and stay resident on the GPU
//    during training; only the per-batch inputs are uploaded (no per-batch readback).
//  - Call SyncToCpuNetwork() to pull weights back into a CPU NeuralNetwork for saving/evaluating.
public class NeuralNetworkGPU : System.IDisposable
{
	public readonly int[] layerSizes;
	readonly int numLayers;
	readonly int maxBatchSize;

	// CPU mirror, used for initial weights and for sync-back (save / evaluate)
	readonly NeuralNetwork cpuNetwork;
	readonly int[] layerActivationTypes; // per layer activation id

	readonly ComputeShader cs;
	readonly int kForwardWeighted, kActivate, kBackpropOutput, kBackpropHidden;
	readonly int kGradientWeights, kGradientBiases, kApplyWeights, kApplyBiases;

	// Per-layer persistent buffers
	readonly ComputeBuffer[] weights, biases, gradW, gradB, weightVel, biasVel;
	readonly ComputeBuffer[] weighted, activations, nodeValues; // sized maxBatch * numNodesOut
	ComputeBuffer inputBuffer;    // maxBatch * inputSize
	ComputeBuffer expectedBuffer; // maxBatch * outputSize

	readonly float[] inputUpload;
	readonly float[] expectedUpload;
	readonly int inputSize;
	readonly int outputSize;

	int costType;

	public NeuralNetworkGPU(int[] layerSizes, int maxBatchSize, Activation.ActivationType hiddenActivation, Activation.ActivationType outputActivation, Cost.CostType costType)
	{
		this.layerSizes = layerSizes;
		this.numLayers = layerSizes.Length - 1;
		this.maxBatchSize = maxBatchSize;
		this.inputSize = layerSizes[0];
		this.outputSize = layerSizes[layerSizes.Length - 1];
		this.costType = (int)costType;

		// Build CPU mirror with identical random init + activation/cost config
		cpuNetwork = new NeuralNetwork(layerSizes);
		cpuNetwork.SetActivationFunction(
			Activation.GetActivationFromType(hiddenActivation),
			Activation.GetActivationFromType(outputActivation));
		cpuNetwork.SetCostFunction(Cost.GetCostFromType(costType));

		layerActivationTypes = new int[numLayers];
		for (int i = 0; i < numLayers; i++)
		{
			var act = (i == numLayers - 1) ? outputActivation : hiddenActivation;
			layerActivationTypes[i] = (int)act;
		}

		cs = Resources.Load<ComputeShader>("NNCompute");
		if (cs == null) throw new System.Exception("NNCompute.compute not found in a Resources folder.");

		kForwardWeighted = cs.FindKernel("ForwardWeighted");
		kActivate = cs.FindKernel("ActivateLayer");
		kBackpropOutput = cs.FindKernel("BackpropOutput");
		kBackpropHidden = cs.FindKernel("BackpropHidden");
		kGradientWeights = cs.FindKernel("GradientWeights");
		kGradientBiases = cs.FindKernel("GradientBiases");
		kApplyWeights = cs.FindKernel("ApplyWeights");
		kApplyBiases = cs.FindKernel("ApplyBiases");

		weights = new ComputeBuffer[numLayers];
		biases = new ComputeBuffer[numLayers];
		gradW = new ComputeBuffer[numLayers];
		gradB = new ComputeBuffer[numLayers];
		weightVel = new ComputeBuffer[numLayers];
		biasVel = new ComputeBuffer[numLayers];
		weighted = new ComputeBuffer[numLayers];
		activations = new ComputeBuffer[numLayers];
		nodeValues = new ComputeBuffer[numLayers];

		for (int i = 0; i < numLayers; i++)
		{
			Layer layer = cpuNetwork.layers[i];
			int nIn = layer.numNodesIn;
			int nOut = layer.numNodesOut;

			weights[i] = new ComputeBuffer(nIn * nOut, sizeof(float));
			biases[i] = new ComputeBuffer(nOut, sizeof(float));
			gradW[i] = new ComputeBuffer(nIn * nOut, sizeof(float));
			gradB[i] = new ComputeBuffer(nOut, sizeof(float));
			weightVel[i] = new ComputeBuffer(nIn * nOut, sizeof(float));
			biasVel[i] = new ComputeBuffer(nOut, sizeof(float));

			weighted[i] = new ComputeBuffer(maxBatchSize * nOut, sizeof(float));
			activations[i] = new ComputeBuffer(maxBatchSize * nOut, sizeof(float));
			nodeValues[i] = new ComputeBuffer(maxBatchSize * nOut, sizeof(float));

			// Upload initial weights/biases (zero the velocity/gradient buffers)
			weights[i].SetData(ToFloat(layer.weights));
			biases[i].SetData(ToFloat(layer.biases));
			weightVel[i].SetData(new float[nIn * nOut]);
			biasVel[i].SetData(new float[nOut]);
		}

		inputBuffer = new ComputeBuffer(maxBatchSize * inputSize, sizeof(float));
		expectedBuffer = new ComputeBuffer(maxBatchSize * outputSize, sizeof(float));
		inputUpload = new float[maxBatchSize * inputSize];
		expectedUpload = new float[maxBatchSize * outputSize];
	}

	public void Learn(DataPoint[] batch, double learnRate, double regularization, double momentum)
	{
		int actualBatch = batch.Length;

		// Upload batch inputs + expected outputs
		System.Array.Clear(inputUpload, 0, inputUpload.Length);
		System.Array.Clear(expectedUpload, 0, expectedUpload.Length);
		for (int s = 0; s < actualBatch; s++)
		{
			double[] inputs = batch[s].inputs;
			for (int j = 0; j < inputSize; j++) inputUpload[s * inputSize + j] = (float)inputs[j];
			double[] expected = batch[s].expectedOutputs;
			for (int j = 0; j < outputSize; j++) expectedUpload[s * outputSize + j] = (float)expected[j];
		}
		inputBuffer.SetData(inputUpload);
		expectedBuffer.SetData(expectedUpload);

		cs.SetInt("batchSize", actualBatch);
		cs.SetInt("costType", costType);

		// ---- Forward pass ----
		for (int i = 0; i < numLayers; i++)
		{
			int nIn = cpuNetwork.layers[i].numNodesIn;
			int nOut = cpuNetwork.layers[i].numNodesOut;
			ComputeBuffer layerInput = (i == 0) ? inputBuffer : activations[i - 1];

			cs.SetInt("numNodesIn", nIn);
			cs.SetInt("numNodesOut", nOut);
			cs.SetInt("activationType", layerActivationTypes[i]);

			cs.SetBuffer(kForwardWeighted, "Weights", weights[i]);
			cs.SetBuffer(kForwardWeighted, "Biases", biases[i]);
			cs.SetBuffer(kForwardWeighted, "LayerInput", layerInput);
			cs.SetBuffer(kForwardWeighted, "WeightedInputs", weighted[i]);
			Dispatch2D(kForwardWeighted, nOut, actualBatch);

			cs.SetBuffer(kActivate, "WeightedInputs", weighted[i]);
			cs.SetBuffer(kActivate, "Activations", activations[i]);
			Dispatch2D(kActivate, nOut, actualBatch);
		}

		// ---- Backprop: output layer ----
		int outIdx = numLayers - 1;
		{
			int nOut = cpuNetwork.layers[outIdx].numNodesOut;
			cs.SetInt("numNodesOut", nOut);
			cs.SetInt("activationType", layerActivationTypes[outIdx]);
			cs.SetBuffer(kBackpropOutput, "Activations", activations[outIdx]);
			cs.SetBuffer(kBackpropOutput, "Expected", expectedBuffer);
			cs.SetBuffer(kBackpropOutput, "WeightedInputs", weighted[outIdx]);
			cs.SetBuffer(kBackpropOutput, "NodeValues", nodeValues[outIdx]);
			Dispatch2D(kBackpropOutput, nOut, actualBatch);
		}

		// ---- Backprop: hidden layers ----
		for (int i = outIdx - 1; i >= 0; i--)
		{
			int nOut = cpuNetwork.layers[i].numNodesOut;          // nodes in this layer
			int nextNOut = cpuNetwork.layers[i + 1].numNodesOut;  // nodes in next layer
			cs.SetInt("numNodesOut", nOut);
			cs.SetInt("nextNumNodesOut", nextNOut);
			cs.SetInt("activationType", layerActivationTypes[i]);
			cs.SetBuffer(kBackpropHidden, "WeightedInputs", weighted[i]);
			cs.SetBuffer(kBackpropHidden, "NodeValues", nodeValues[i]);
			cs.SetBuffer(kBackpropHidden, "NextWeights", weights[i + 1]);
			cs.SetBuffer(kBackpropHidden, "NextNodeValues", nodeValues[i + 1]);
			Dispatch2D(kBackpropHidden, nOut, actualBatch);
		}

		// ---- Gradients ----
		for (int i = 0; i < numLayers; i++)
		{
			int nIn = cpuNetwork.layers[i].numNodesIn;
			int nOut = cpuNetwork.layers[i].numNodesOut;
			ComputeBuffer layerInput = (i == 0) ? inputBuffer : activations[i - 1];

			cs.SetInt("numNodesIn", nIn);
			cs.SetInt("numNodesOut", nOut);

			cs.SetBuffer(kGradientWeights, "GradientW", gradW[i]);
			cs.SetBuffer(kGradientWeights, "LayerInput", layerInput);
			cs.SetBuffer(kGradientWeights, "NodeValues", nodeValues[i]);
			Dispatch2D(kGradientWeights, nIn, nOut);

			cs.SetBuffer(kGradientBiases, "GradientB", gradB[i]);
			cs.SetBuffer(kGradientBiases, "NodeValues", nodeValues[i]);
			Dispatch1D(kGradientBiases, nOut);
		}

		// ---- Apply gradients ----
		// Match CPU: learnRate passed to ApplyGradients is learnRate / batchSize
		float effectiveLearnRate = (float)(learnRate / actualBatch);
		float weightDecay = (float)(1.0 - regularization * effectiveLearnRate);
		cs.SetFloat("learnRate", effectiveLearnRate);
		cs.SetFloat("momentum", (float)momentum);
		cs.SetFloat("weightDecay", weightDecay);

		for (int i = 0; i < numLayers; i++)
		{
			int nIn = cpuNetwork.layers[i].numNodesIn;
			int nOut = cpuNetwork.layers[i].numNodesOut;

			cs.SetInt("numNodesIn", nIn);
			cs.SetInt("numNodesOut", nOut);

			cs.SetBuffer(kApplyWeights, "Weights", weights[i]);
			cs.SetBuffer(kApplyWeights, "GradientW", gradW[i]);
			cs.SetBuffer(kApplyWeights, "WeightVelocities", weightVel[i]);
			Dispatch1D(kApplyWeights, nIn * nOut);

			cs.SetBuffer(kApplyBiases, "Biases", biases[i]);
			cs.SetBuffer(kApplyBiases, "GradientB", gradB[i]);
			cs.SetBuffer(kApplyBiases, "BiasVelocities", biasVel[i]);
			Dispatch1D(kApplyBiases, nOut);
		}
	}

	// Pull GPU weights back into the CPU network (for saving / evaluating).
	public NeuralNetwork SyncToCpuNetwork()
	{
		for (int i = 0; i < numLayers; i++)
		{
			Layer layer = cpuNetwork.layers[i];

			float[] w = new float[layer.weights.Length];
			weights[i].GetData(w);
			for (int j = 0; j < w.Length; j++) layer.weights[j] = w[j];

			float[] b = new float[layer.biases.Length];
			biases[i].GetData(b);
			for (int j = 0; j < b.Length; j++) layer.biases[j] = b[j];
		}
		return cpuNetwork;
	}

	void Dispatch2D(int kernel, int xCount, int yCount)
	{
		cs.GetKernelThreadGroupSizes(kernel, out uint tgx, out uint tgy, out uint tgz);
		int gx = Mathf.CeilToInt(xCount / (float)tgx);
		int gy = Mathf.CeilToInt(yCount / (float)tgy);
		cs.Dispatch(kernel, gx, gy, 1);
	}

	void Dispatch1D(int kernel, int xCount)
	{
		cs.GetKernelThreadGroupSizes(kernel, out uint tgx, out uint tgy, out uint tgz);
		int gx = Mathf.CeilToInt(xCount / (float)tgx);
		cs.Dispatch(kernel, gx, 1, 1);
	}

	static float[] ToFloat(double[] src)
	{
		float[] dst = new float[src.Length];
		for (int i = 0; i < src.Length; i++) dst[i] = (float)src[i];
		return dst;
	}

	public void Dispose()
	{
		ReleaseAll(weights);
		ReleaseAll(biases);
		ReleaseAll(gradW);
		ReleaseAll(gradB);
		ReleaseAll(weightVel);
		ReleaseAll(biasVel);
		ReleaseAll(weighted);
		ReleaseAll(activations);
		ReleaseAll(nodeValues);
		inputBuffer?.Release();
		expectedBuffer?.Release();
	}

	static void ReleaseAll(ComputeBuffer[] buffers)
	{
		if (buffers == null) return;
		for (int i = 0; i < buffers.Length; i++) buffers[i]?.Release();
	}
}
