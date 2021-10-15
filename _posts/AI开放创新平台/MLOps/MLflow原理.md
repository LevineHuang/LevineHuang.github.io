# MLflow: A Machine Learning Lifecycle Platform

[TOC]

### 1、机器学习项目开发过程中面对的难点包括：

1. there are a myriad tools。机器学习项目从数据预处理到模型训练，开发者需要管理众多开发工具。
2. I t's hard to track experiments.管理不同算法的参数设置、代码、和实验数据是困难的。
3. it's hard to reproduce results.没有版本细节跟踪的情况下，再现模型一般会出现问题。
4. it's hard to deploy ML.部署模型时其依赖的工具与环境难以管理。

因此提出一种机器学习全流程管理工具——MLflow。



### 2、MLflow功能组件：

- [MLflow Tracking](https://mlflow.org/docs/latest/tracking.html): An API to log parameters, code, and results in machine learning experiments and compare them using an interactive UI.
- [MLflow Projects](https://mlflow.org/docs/latest/projects.html): A code packaging format for reproducible runs using Conda and Docker, so you can share your ML code with others.
- [MLflow Models](https://mlflow.org/docs/latest/models.html): A model packaging format and tools that let you easily deploy the same model (from any ML library) to batch and real-time scoring on platforms such as Docker, Apache Spark, Azure ML and AWS SageMaker.
- [MLflow Model Registry](https://mlflow.org/docs/latest/model-registry.html): A centralized model store, set of APIs, and UI, to collaboratively manage the full lifecycle of MLflow Models.



### 3、MLflow Tracking

Mlflow  tracking组件是用来存储机器学习运行中的参数、代码版本、metrics和输出文件的API和UI功能，以方便后续可视化结果。

#### 1、Concepts

基于runs组织存储代码片段的执行结果。

#### 2、where runs are recorded

运行结果可以被存储到本地文件，类sql兼容数据库，服务端。默认存储在'./mlruns'文件夹下，随后可以在UI界面内对比结果。

#### 3、logging data to runs 

- Logging functions 
- Launching  multiplie runs in one program
- Performance  tracking with metrics
- Visualizing  metrics

#### 4、automatic logging

不用指定明确的日志状态，自动完成metrics、parameters和models的记录工作。

目前支持：

- [Scikit-learn (experimental)](https://www.mlflow.org/docs/latest/tracking.html#scikit-learn-experimental)
- [TensorFlow and Keras (experimental)](https://www.mlflow.org/docs/latest/tracking.html#tensorflow-and-keras-experimental)
- [Gluon (experimental)](https://www.mlflow.org/docs/latest/tracking.html#gluon-experimental)
- [XGBoost (experimental)](https://www.mlflow.org/docs/latest/tracking.html#xgboost-experimental)
- [LightGBM (experimental)](https://www.mlflow.org/docs/latest/tracking.html#lightgbm-experimental)
- [Statsmodels (experimental)](https://www.mlflow.org/docs/latest/tracking.html#statsmodels-experimental)
- [Spark (experimental)](https://www.mlflow.org/docs/latest/tracking.html#spark-experimental)
- [Fastai (experimental)](https://www.mlflow.org/docs/latest/tracking.html#fastai-experimental)
- [Pytorch (experimental)](https://www.mlflow.org/docs/latest/tracking.html#pytorch-experimental)

#### 5、organizing runs in experiments 

为实验创建名称，方便管理。

#### 6、tracking UI

默认保存在‘./mlruns’文件夹下，以run id为文件名，在同级目录启动mlflow ui命令，即可访问UI界面。

UI界面具备一下功能：

- Experiment-based run listing and comparison
- Searching for runs by parameter or metric value
- Visualizing run metrics
- Downloading run results

#### 7、querying runs programmatically

#### 8、MLflow Tracking Servers

- [Storage](https://www.mlflow.org/docs/latest/tracking.html#storage)
- [Networking](https://www.mlflow.org/docs/latest/tracking.html#networking)
- [Logging to a Tracking Server](https://www.mlflow.org/docs/latest/tracking.html#logging-to-a-tracking-server)

#### 9、system tags

标签命令



### 4、MLflow Projects

#### 1、Overview

MLflow Projects的核心功能是描述并组织你的代码，以便让他人简单复用。

- 工程名
- 工程入口与运行参数
- 环境依赖记录，包括 [Conda environments](https://www.mlflow.org/docs/latest/projects.html#project-conda-environments) 和 [Docker containers](https://www.mlflow.org/docs/latest/projects.html#project-docker-container-environments)

#### 2、Specifying Projects

##### 1、Project Environments

目前支持三种项目环境：

- Conda environment
- Docker container environment，[Dockerized Model Training with MLflow](https://github.com/mlflow/mlflow/tree/master/examples/docker) 
- system environment.

##### 2、Project Directories

##### 3、MLproject File

YAML格式的文件，可以指定工程更详细的入口信息或环境信息。

##### 4、Specifying an Environment

This section describes how to specify Conda and Docker container environments in an `MLproject` file.

##### 5、Command Syntax

##### 6、Specifying Parameters

MLflow allows specifying a data type and default value for each parameter.

#### 3、Running Projects

mlflow提供启动工程的两种方式：

- the  [command-line tool](https://www.mlflow.org/docs/latest/cli.html#cli)
- the [`mlflow.projects.run()`](https://www.mlflow.org/docs/latest/python_api/mlflow.projects.html#mlflow.projects.run) Python API.

##### 1、Run an MLflow Project on Kubernetes (experimental)

#### 4、Iterating Quickly

#### 5、Building Multistep Workflows

[Multistep Workflow Example project](https://github.com/mlflow/mlflow/tree/master/examples/multistep_workflow)



### 5、MLflow Models

MLflow 的模型组件提供了一种将机器学习模型打包成多种格式的规范，这些格式规范被称为“flavor”。MLflow 提供了多种工具来部署不同 flavor 的模型。每个 MLflow 模型被保存成一个目录，目录中包含了任意模型文件和一个 MLmodel 描述符文件，文件中列出了相应的 flavor。

#### Storage Format

Each MLflow Model is a directory containing arbitrary files, together with an `MLmodel` file in the root of the directory that can define multiple *flavors* that the model can be viewed in.

```sh
# Directory written by mlflow.sklearn.save_model(model, "my_model")
my_model/
├── MLmodel
├── model.pkl
├── conda.yaml  # mlflow自动记录或人工在保存模型时通过参数显示定义
└── requirements.txt  
```

And its `MLmodel` file describes two flavors:

Each flavor has a string name and a dictionary of key-value attributes, where the values can be any object that can be serialized to YAML.

MLflow provides several standard flavors that might be useful in your applications. Specifically, many of its deployment tools support these flavors, so you can export your own model in one of these flavors to benefit from all these tools。

```sh
time_created: 2018-05-25T17:28:53.35

flavors:
  sklearn:
    sklearn_version: 0.19.1
    pickled_model: model.pkl
  python_function:
    loader_module: mlflow.sklearn
```

模型元数据信息：

- time_created

- run_id：与[MLflow Tracking](https://www.mlflow.org/docs/latest/tracking.html#tracking)的试验运行ID对应，以便向上溯源

- [model signature](https://www.mlflow.org/docs/latest/models.html#model-signature) in JSON format，描述模型的输入、输出schema，支持column-based 或 tensor-based 两种形式，可通过infer_signature从数据集从自动推断或者人工显示定义。模型仓库中可查看。

  根据模型的签名检查提供的输入，如果输入不兼容，则会引发异常。 在调用底层模型实现之前，强制校验。

  - Name Ordering ：If there are any missing inputs, MLflow will raise an exception. Extra inputs that were not declared in the signature will be ignored. If the input schema in the signature defines input names, input matching is done by name and the inputs are reordered to match the signature. If the input schema does not have input names, matching is done by position
  - Input Type：perform safe type conversions if necessary. If the types cannot be made compatible, MLflow will raise an error.

- input_example,可通过infer_signature从数据集从自动推断或者人工显示定义，以input_example.json保存在运行试验对应输出的模型文件中。



### 6、MLflow Model Registry

#### 模型注册

The MLflow Model Registry component is a centralized model store, set of APIs, and UI, to collaboratively manage the full lifecycle of an MLflow Model. It provides model lineage (which MLflow experiment and run produced the model), model versioning, stage transitions (for example from staging to production), and annotations.

- 模型名称、模型 版本
- 模型及具体版本的描述、注释

注册方式：

- 试验页面，可视化操作注册
- 通过API在保存模型时注册：if a registered model with the name doesn’t exist, the method registers a new model and creates Version 1. If a registered model with the name exists, the method creates a new model version.
  - 训练代码中，完成训练后紧接着保存模型 
  - 训练完成后，通过run_id注册对应的模型
- 之前未使用mlflow的外部模型导入

#### 模型管理

模型增删改查，均提供对应API

模型所处状态切换：*Staging*, *Production* or *Archived*. 根据模型监控的结果和模型更新策略，调用API切换模型状态，从而更新线上模型 

模型版本可视化对比

模型向上溯源

#### 模型部署

MLflow 提供了将常见模型部署到不同平台的工具。例如，任何支持 python_function 的模型都可以部署到基于 Docker 的 REST 服务器或云平台上（如 Azure ML 和 AWS SageMaker），也可以作为 Apache Spark 的用户定义函数，用于进行批量和流式推断。

 Any MLflow Python model is expected to be loadable as a `python_function` model. 

the `python_function` model flavor defines a generic filesystem [model format](https://www.mlflow.org/docs/latest/python_api/mlflow.pyfunc.html#pyfunc-filesystem-format) for Python models and provides utilities for saving and loading models to and from this format. The format is self-contained in the sense that it includes all the information necessary to load and use a model. **定义了模型的加载方式和推理逻辑**。

Dependencies are stored either directly with the model or referenced via conda environment. This model format allows other tools to integrate their models with MLflow.

那么，如何将模型保存为python_function呢？

- Most `python_function` models are saved as part of other model flavors - for example, all mlflow built-in flavors include the `python_function` flavor in the exported models. 

- the [`mlflow.pyfunc`](https://www.mlflow.org/docs/latest/python_api/mlflow.pyfunc.html#module-mlflow.pyfunc) module defines functions for creating `python_function` models explicitly. 

  creating MLflow Models with the `python_function` flavor that contain user-specified code and *artifact* (file) dependencies. These artifact dependencies may include serialized models produced by any Python ML library.

如何加载python_function模型？

- 通过调用 [`mlflow.pyfunc.load_model()`](https://www.mlflow.org/docs/latest/python_api/mlflow.pyfunc.html#mlflow.pyfunc.load_model)函数，该方式假设所有依赖项已经具备，因此不会检查或安装任何依赖。
- deploy models with automatic dependency management

模型加载后，即可通过 [`predict`](https://www.mlflow.org/docs/latest/python_api/mlflow.pyfunc.html#mlflow.pyfunc.PyFuncModel.predict) 函数调用。



**MLflow内置部署工具**

MLflow provides tools for deploying MLflow models on a local machine and to several production environments. Not all deployment methods are available for all model flavors.

- [Deploy MLflow models](https://www.mlflow.org/docs/latest/models.html#deploy-mlflow-models)
- [Deploy a `python_function` model on Microsoft Azure ML](https://www.mlflow.org/docs/latest/models.html#deploy-a-python-function-model-on-microsoft-azure-ml)
- [Deploy a `python_function` model on Amazon SageMaker](https://www.mlflow.org/docs/latest/models.html#deploy-a-python-function-model-on-amazon-sagemaker)
- [Export a `python_function` model as an Apache Spark UDF](https://www.mlflow.org/docs/latest/models.html#export-a-python-function-model-as-an-apache-spark-udf)

部署方式：

- [serve](https://www.mlflow.org/docs/latest/cli.html#mlflow-models-serve) deploys the model as a local REST API server.
- [build_docker](https://www.mlflow.org/docs/latest/cli.html#mlflow-models-build-docker) packages a REST API endpoint serving the model as a docker image.
- [predict](https://www.mlflow.org/docs/latest/cli.html#mlflow-models-predict) uses the model to generate a prediction for a local CSV or JSON file. Note that this method only supports DataFrame input.

例如：

```shell
#!/usr/bin/env sh

# Set environment variable for the tracking URL where the Model Registry resides
export MLFLOW_TRACKING_URI=http://localhost:5000

# Serve the production model from the model registry
mlflow models serve -m "models:/sk-learn-random-forest-reg-model/Production"
```

**自定义部署**

MLflow provides a pluggable [mlflow.deployments Python API](https://www.mlflow.org/docs/latest/python_api/mlflow.deployments.html#mlflow.deployments) and [mlflow deployments CLI](https://www.mlflow.org/docs/latest/cli.html#mlflow-deployments) for deploying models to custom targets and environments. 

例如：通过API部署：mlflow.deployments.get_deploy_client(*target_uri*)

```python
from mlflow.deployments import get_deploy_client
import pandas as pd
client = get_deploy_client('redisai')
# Deploy the model stored at artifact path 'myModel' under run with ID 'someRunId'. The
# model artifacts are fetched from the current tracking server and then used for deployment.
client.create_deployment("spamDetector", "runs:/someRunId/myModel")
# Load a CSV of emails and score it against our deployment
emails_df = pd.read_csv("...")
prediction_df = client.predict_deployment("spamDetector", emails_df)
# List all deployments, get details of our particular deployment
print(client.list_deployments())
print(client.get_deployment("spamDetector"))
# Update our deployment to serve a different mode
client.update_deployment("spamDetector", "runs:/anotherRunId/myModel")
# Delete our deployment
client.delete_deployment("spamDetector")

```



### mlflow总结

优点：

1.试验管理，易用的试验参数追踪，可视化对比

2.模型管理，模型格式标准化

3.存储、数据库可扩展、自定义

4.开源，社区支持，丰富API

缺点：

1.模型训练、模型部署为串成完整的pipeline，需人工串接

2.模型部署



疑问：

线上部署模型与模型状态的关系是什么?

基于mlflow模型仓库进行模型管理。如何与KFServing结合，增强模型发布的灵活性和模型服务的高可用？



