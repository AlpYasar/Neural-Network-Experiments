using System.Collections;
using System.Collections.Generic;
using UnityEngine;

public class NetworkTrainer : MonoBehaviour
{
	public event System.Action<int> onEpochComplete;
	public event System.Action onTrainingStarted;

	public string networkSaveName = "TestNetwork";
	[Range(0, 1)] public float trainingSplit = 0.8f;

	[Tooltip("Run the entire training pipeline on the GPU via compute shaders (float32). Leave off for the original CPU implementation.")]
	public bool useGPU = false;

	public HyperParameters hyperParameters;

	[Space()]
	public TrainingSessionInfo sessionInfo;

	ImageLoader imageLoader;
	DataPoint[] allData;
	DataPoint[] trainingData;
	DataPoint[] validationData;
	Batch[] trainingBatches;

	// State
	public NeuralNetwork neuralNetwork { get; private set; }
	NeuralNetworkGPU neuralNetworkGPU;
	bool trainingActive;
	int batchIndex;
	double currentLearnRate;
	bool hasLoaded;
	int epochCount;


	void Start()
	{
		StartTrainingSession();
	}

	void Update()
	{
		if (trainingActive)
		{
			Run();
		}
	}

	public void StartTrainingSession()
	{
		if (!hasLoaded)
		{
			LoadData();
		}

		if (useGPU)
		{
			neuralNetworkGPU?.Dispose();
			neuralNetworkGPU = new NeuralNetworkGPU(
				hyperParameters.layerSizes,
				hyperParameters.minibatchSize,
				hyperParameters.activationType,
				hyperParameters.outputActivationType,
				hyperParameters.costType);
			// Keep the public CPU network non-null and in sync for displays / save / evaluate
			neuralNetwork = neuralNetworkGPU.SyncToCpuNetwork();
		}
		else
		{
			neuralNetwork = new NeuralNetwork(hyperParameters.layerSizes);
			var activation = Activation.GetActivationFromType(hyperParameters.activationType);
			var outputLayerActivation = Activation.GetActivationFromType(hyperParameters.outputActivationType);
			neuralNetwork.SetActivationFunction(activation, outputLayerActivation);
			neuralNetwork.SetCostFunction(Cost.GetCostFromType(hyperParameters.costType));
		}

		sessionInfo = new TrainingSessionInfo(trainingBatches.Length);
		sessionInfo.StartTimer();

		currentLearnRate = hyperParameters.initialLearningRate;
		batchIndex = 0;
		epochCount = 0;
		trainingActive = true;
		onTrainingStarted?.Invoke();
	}

	void LoadData()
	{
		imageLoader = FindObjectOfType<ImageLoader>();
		allData = imageLoader.GetAllData();
		(trainingData, validationData) = DataSetHelper.SplitData(allData, trainingSplit);
		trainingBatches = DataSetHelper.CreateMiniBatches(trainingData, hyperParameters.minibatchSize);
		hasLoaded = true;
	}



	void Run()
	{
		var sw = System.Diagnostics.Stopwatch.StartNew();

		while (sw.ElapsedMilliseconds < 16)
		{
			if (useGPU)
			{
				neuralNetworkGPU.Learn(trainingBatches[batchIndex].data, currentLearnRate, hyperParameters.regularization, hyperParameters.momentum);
			}
			else
			{
				neuralNetwork.Learn(trainingBatches[batchIndex].data, currentLearnRate, hyperParameters.regularization, hyperParameters.momentum);
			}
			sessionInfo.BatchCompleted();
			batchIndex++;

			if (batchIndex >= trainingBatches.Length)
			{
				EpochCompleted();
			}
		}

		UpdateSessionInfo();
	}

	void EpochCompleted()
	{
		onEpochComplete?.Invoke(epochCount);

		batchIndex = 0;
		epochCount++;
		DataSetHelper.ShuffleBatches(trainingBatches);
		currentLearnRate = (1.0 / (1.0 + hyperParameters.learnRateDecay * epochCount)) * hyperParameters.initialLearningRate;
	}

	void UpdateSessionInfo()
	{
		sessionInfo.currentLearnRate = currentLearnRate;
	}

	public void Save()
	{
		SyncIfGPU();
		string path = System.IO.Path.Combine(System.IO.Directory.GetCurrentDirectory(), "Assets", networkSaveName + ".json");
		NetworkSaveData.SaveToFile(neuralNetwork, path);
		Debug.Log("Saved network to: " + path);
	}

	public void Save(string path, string fileName)
	{
		SyncIfGPU();
		string fullPath = System.IO.Path.Combine(path, fileName + ".json");
		NetworkSaveData.SaveToFile(neuralNetwork, fullPath);
	}

	// In GPU mode the weights live on the GPU; pull them back into the CPU network first.
	void SyncIfGPU()
	{
		if (useGPU && neuralNetworkGPU != null)
		{
			neuralNetwork = neuralNetworkGPU.SyncToCpuNetwork();
		}
	}

	public EvaluationData Evaluate(bool useValidationSet = true)
	{
		if (useGPU && neuralNetworkGPU != null)
		{
			neuralNetwork = neuralNetworkGPU.SyncToCpuNetwork();
		}
		var data = (useValidationSet) ? validationData : trainingData;
		return NetworkEvaluator.Evaluate(neuralNetwork, data);
	}

	void OnDestroy()
	{
		neuralNetworkGPU?.Dispose();
		neuralNetworkGPU = null;
	}

}
