```
export MLFLOW_TRACKING_URI=http://<remote_server_ip>:<exposed_port_for_mlflow>
export MLFLOW_S3_ENDPOINT_URL=http://<remote_server_ip>:<exposed_port_for_artifact_root>

export AWS_ACCESS_KEY_ID=<enter_aws_access_key_id>
export AWS_SECRET_ACCESS_KEY=<enter_aws_secret_access_key>



export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
export MLFLOW_S3_ENDPOINT_URL=http://127.0.0.1:9000
export AWS_ACCESS_KEY_ID=minio123
export AWS_SECRET_ACCESS_KEY=minio123
```

**mlflow 运行模式**

1.项目模型文件、配置文件以及对应的模型训练试验参数、指标信息均储存在本地文件系统

2.采样外部储存系统，项目模型文件、配置文件存储在对象存储系统如minio中，对应的模型训练试验参数、指标信息存储到配置的数据库中

- 启动mlflow server，在启动server时指定模型存储系统的路径、数据库的连接方式

  ```shell
  mlflow server -p 5000 \
  --host 0.0.0.0 \
  --backend-store-uri mysql+pymysql://'mlflow-user':'mlflow-user'@localhost:3306/mlflowruns \
  --default-artifact-root ./mlruns
  
  mlflow server -p 5000 \
  --host 0.0.0.0 \
  --backend-store-uri mysql+pymysql://'mlflow-user':'mlflow-user'@localhost:3306/mlflowruns \
  --default-artifact-root s3://mlflow

- 开发模型训练代码，调用mlflow API进行参数追踪和模型存储，mlflow会自动将训练好的模型文件、配置文件存储到配置的存储系统中，会把试验参数、评估指标自动存储到配置的数据库中。
- mlflow ui从数据库中读取相关数据，进行试验详情、模型详情以及对比等页面展示



minio账号：

RootUser: minioadmin
RootPass: minioadmin

mysql账号：

root：123@root

mlflow-user:mlflow-user

```sql
CREATE USER 'mlflow-user' IDENTIFIED BY '123@root';
CREATE DATABASE 'mlflowruns';
GRANT ALL PRIVILEGES ON mlflowruns.* TO 'mlflow-user';
```







