# Week 04 - Serverless ML Deployment
Date: `22-09-2026`

## Overview

This week was about getting a trained model into production. We compared server based deployment with serverless, then walked through deploying the Auto MPG model on AWS Lambda using the Serverless Framework, with the model stored in S3 and the dependencies packaged as a container image in ECR. We also covered the problems that come with heavy ML libraries on Lambda and how `serverless.yml` ties the infrastructure together. The example project is the instructor's repo: [ml-inference-architectures](https://github.com/gihan-liyanage/ml-inference-architectures).

## Key Concepts

**Server based deployment:** the server is always running, so we're charged even when there's no traffic. Manually spinning servers down when they're idle isn't practical.

**Serverless:** the cloud provider manages the servers for us and we pay for what we use. All the big cloud providers offer it. On AWS the service is Lambda.

**Infrastructure as code (IaC):** we define the infrastructure in code (a config file) instead of clicking through a console. We use the Serverless Framework for this.

**Model storage:** the trained model has to live somewhere the function can read it from. Options are bucket storage like S3, or model storage like AWS SageMaker.

**Lambda container images:** Lambda can run a Docker image built from our code and dependencies. The images are stored in ECR (Elastic Container Registry), and from there they can run on any compute when needed.

## What I Learnt

### Server based vs serverless

With a server based setup the machine is on 24x7. When traffic is low we still pay for it, and turning servers off by hand every time isn't realistic. Serverless fixes this because the provider manages the servers and runs our code only when a request comes in.

### The Serverless Framework

The Serverless Framework lets us define our infrastructure as code and deploy it to a cloud provider, including AWS Lambda. We looked at v3 and v4. v3 is free, while v4 needs a paid licence for larger organisations.

### Where to store the model

- A bucket in S3. This is what the example project uses, with the model saved as a joblib file.
- A model store like AWS SageMaker.

Lambda connects easily to both S3 and ECR. Keeping the model in S3 instead of inside the image means we can retrain and upload a new model without rebuilding the whole image.

```mermaid
flowchart LR
    Client["Client"] --> API["API Gateway"]
    API --> L["Lambda function"]
    ECR[("ECR: container image")] -. "runs image from" .-> L
    S3[("S3: model.joblib")] -. "loads model from" .-> L

    classDef default fill:#c9dcf5,stroke:#5b7fb5,stroke-width:2px,color:#000;
    classDef lambda fill:#ffe1b8,stroke:#d98b19,stroke-width:2px,color:#000;
    classDef store fill:#fff0c7,stroke:#d6a72c,stroke-width:2px,color:#000;
    class L lambda;
    class ECR,S3 store;
```

### Lambda, containers and package size

A Lambda function is also sort of a container. We can build a Docker image, push it to ECR, and have Lambda load it.

The problem is that our dependencies are heavy. We need pydantic, joblib, scikit-learn and more, and Lambda has limits on how big the deployment can be. A zip package is capped at 250 MB unzipped, while a container image can go up to 10 GB, so the image route is the easier one for ML.

Ways to deal with the size:
- **Lambda layers:** a layer is a separate zip of libraries that gets attached to a function, so the dependencies don't have to sit inside the function's own package. We used these for the size issue, but they're hard to manage and we ran into version incompatibilities (a layer built for a different Python version or architecture than the function).
- **EFS (Elastic File System):** another option AWS has. A file system we can attach to the function and keep the large files on.
- **Container images from ECR:** what the example project does.

### Time limits

A Lambda invocation usually stops after 15 minutes. If we need longer, Lambda durable functions can run for up to one year.

### Using this for training pipelines

For classical ML model training pipelines, we can use this serverless setup instead of SageMaker. It gives us easy control and keeps the cost low.

### The main parts of serverless.yml

The `serverless.yml` file in the example project describes the whole service. The Serverless Framework turns it into a CloudFormation template and deploys that.

| Section | What it holds |
|---|---|
| `service`, `frameworkVersion` | Name of the service and the Serverless version it targets (v3 here) |
| `custom` | Our own variables, e.g. the model bucket name and the model file's key |
| `provider` | Cloud, stage, region, timeout, environment variables, IAM permissions (e.g. `s3:GetObject` on the model file) and the ECR image to build |
| `functions` | The Lambda function, its image and architecture, and the events that trigger it (here `POST /predict` over an HTTP API) |
| `resources` | Extra AWS resources to create, written as raw CloudFormation |

We can define resources to create right inside this file. For example, the S3 bucket for the models is created there, and we can turn on bucket versioning:

```yaml
resources:
  Resources:
    MlModelsBucket:
      Type: AWS::S3::Bucket
      Properties:
        BucketName: ${self:custom.modelBucketName}
        VersioningConfiguration:
          Status: Enabled
```

### Deploying

1. Install the AWS CLI and set up credentials.
2. Deploy with the Serverless Framework (`sls deploy`). This builds the image, pushes it to ECR, and creates the Lambda, API and S3 bucket through CloudFormation.
3. Upload the exported model file to the S3 bucket.

Inside the function, we use **Boto3**, the AWS SDK for Python, to create an S3 client and download the model from the bucket. Then `joblib` loads it for predictions.
