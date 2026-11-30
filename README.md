# AWS Deep Learning Desktop with Amazon DCV

Launch an AWS deep learning desktop with [Amazon DCV](https://aws.amazon.com/hpc/dcv/) for developing, training, testing, and visualizing deep learning, and generative AI models.

## Overview

**Supported AMIs:**
* Ubuntu Server Pro 24.04 LTS, Version 20251212 (Default)

**Supported EC2 Instance Types:**
* **Trainium/Inferentia:** [trn1](https://aws.amazon.com/ec2/instance-types/trn1/), [trn2](https://aws.amazon.com/ec2/instance-types/trn2/), [inf2](https://aws.amazon.com/ec2/instance-types/inf2/)
* **GPU:** [g4](https://aws.amazon.com/ec2/instance-types/g4/), [g5](https://aws.amazon.com/ec2/instance-types/g5/), [g6](https://aws.amazon.com/ec2/instance-types/g6/), [p3](https://aws.amazon.com/ec2/instance-types/p3/), [p4](https://aws.amazon.com/ec2/instance-types/p4/), [p5](https://aws.amazon.com/ec2/instance-types/p5/)
* **General Purpose:** Selected [m5](https://aws.amazon.com/ec2/instance-types/m5/), [c5](https://aws.amazon.com/ec2/instance-types/c5/), [r5](https://aws.amazon.com/ec2/instance-types/r5/)

**Key Features:**
* Generative AI [Inference](#generative-ai-inference-testing) and [Training](#generative-ai-training-testing)
* [Amazon SageMaker AI](#amazon-sagemaker-ai) integration

**Deployment Options:**
* [Quick Start (Basic)](#quick-start-basic) — Minimal configuration. Automatically uses the default VPC and public subnets. No EC2 key pair or S3 bucket required. Recommended for most users.
* [Advanced Setup](#advanced-setup) — Full control over VPC, subnets, security groups, EFS, FSx for Lustre, S3, and SSH key pair.  Recommended for advanced users.

## Getting Started

### Prerequisites

**Requirements:**
* [AWS Account](https://aws.amazon.com/account/) with [Administrator job function](https://docs.aws.amazon.com/IAM/latest/UserGuide/access_policies_job-functions.html) access

**Supported AWS Regions:**
us-east-1, us-east-2, us-west-2, eu-west-1, eu-west-3, eu-central-1, ap-southeast-1, ap-southeast-2, ap-northeast-1, ap-northeast-2, ap-south-1

## Quick Start (Basic)

The basic template automatically discovers the default VPC and its public subnets, uses an Auto Scaling Group for capacity resilience across Availability Zones, and uses AWS Systems Manager (SSM) Session Manager instead of SSH key pairs.

### Setup Steps

1. **Select your [AWS Region](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/using-regions-availability-zones.html)** from the supported regions above

2. **Get Your Public IP:** Use [AWS check ip](http://checkip.amazonaws.com/) to find your public IP address (needed for `DesktopAccessCIDR` parameter, append `/32` to your IP)

3. **Clone Repository:** Clone this repository to your laptop:
   ```bash
   git clone https://github.com/aws-samples/aws-deep-learning-ami-ubuntu-dcv-desktop.git
   ```

### Launch the Desktop

Create a CloudFormation stack using the [deep-learning-ubuntu-desktop-basic.yaml](deep-learning-ubuntu-desktop-basic.yaml) template (see [Basic Template Parameters](#basic-template-parameters)) using
[AWS Management Console](https://docs.aws.amazon.com/AWSCloudFormation/latest/UserGuide/cfn-console-create-stack.html), or if you prefer CLI, run following commands in a terminal window:

   ```bash
   cd ~/aws-deep-learning-ami-ubuntu-dcv-desktop
   bash quick-start.sh
   ```

**Important:** The template creates [IAM](https://aws.amazon.com/iam/) resources:
* **Console:** Check "I acknowledge that AWS CloudFormation might create IAM resources" during review
* **CLI:** Uses `--capabilities CAPABILITY_NAMED_IAM` flag

**Note:** The stack waits for UserData to complete before marking as `CREATE_COMPLETE`. This can take 30-60 minutes depending on the instance type and software installations. Do not proceed until the stack status shows `CREATE_COMPLETE`.

### Connect via SSM Session Manager

1. Wait for stack status to show `CREATE_COMPLETE` in CloudFormation console
2. Find your desktop instance in EC2 console (tagged with your stack name)
3. Select the instance and click **Connect** → **Session Manager** → **Start session**
4. Set a password for the `ubuntu` user:
   ```bash
   sudo passwd ubuntu
   ```

### Connect via Amazon DCV Client

1. Download and install the [Amazon DCV client](https://docs.aws.amazon.com/dcv/latest/userguide/client.html) on your laptop
2. Find the public IP of your instance in the EC2 console
3. Connect to `https://<public-ip>:8443` using the DCV client
4. Login as user `ubuntu` with the password you set via SSM
5. **Do not upgrade the OS version** when prompted on first login
6. Configure **Software Updater** to only apply security updates automatically (avoid non-security updates unless you're an advanced user)

### Basic Template Parameters

| Parameter Name | Description |
| --- | ----------- |
| AWSUbuntuAMIType | **Required**. Selects the AMI type. |
| DesktopAccessCIDR | **Required**. Public IP CIDR range for DCV desktop access. Use [AWS check ip](http://checkip.amazonaws.com/) to find your public IP address, append `/32`. |
| DesktopInstanceType | **Required**. Amazon EC2 instance type. |
| EBSOptimized | **Required**. Enable [network optimization for EBS](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ebs-optimized.html) (default is **true**). |
| EbsVolumeSize | **Required**. Size of EBS volume in GB (default is 1000 GB). |
| EbsVolumeType | **Required**. [EBS volume type](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ebs-volume-types.html) (default is gp3). |

### Basic Template Stack Outputs

| Output | Description |
| --- | ----------- |
| Ami | AMI used for the desktop instance |
| VpcId | Default VPC ID discovered by the template |
| SubnetIds | Public subnet IDs used by the Auto Scaling Group |
| InstanceProfileArn | IAM instance profile ARN |
| SecurityGroupId | Desktop security group ID |

## Preinstalled Development Tools

The desktop comes with several development tools pre-configured:

* **Visual Studio Code** - Full-featured code editor with extensions
* **Kiro** - AI-powered IDE for assisted development
* **Claude Code CLI** - Command-line interface for Claude AI
* **Miniconda3** - Python environment manager at `/home/ubuntu/miniconda3`
* **Docker** - Container runtime for inference and training workloads
* **AWS CLI** - Pre-configured with IAM role credentials
* **JupyterLab** - Interactive notebook environment

## Using the Desktop

### Generative AI Inference Testing

The desktop provides comprehensive inference testing frameworks for LLMs and embedding models. See [Inference Testing Guide](./gen-ai-inference-testing/README.md) for complete documentation.

**Note:**
Once you have successfully connected to the Deep Learning Desktop with the DCV client, perform the following steps:
1. Clone the project's git repository to your home directory:
```bash
   cd ~ && git clone <repository-url>
```
2. Open the cloned repository in your preferred IDE: Kiro (recommended), Visual Studio Code, or Claude Code CLI (all are pre-installed).

**Supported Inference Servers:**
* [Triton Inference Server](https://github.com/triton-inference-server) - NVIDIA's production inference server
* [DJL Serving](https://docs.djl.ai/master/docs/serving/serving/docs/lmi/index.html) - Deep Java Library with LMI
* OpenAI-compatible Server - Standard OpenAI API interface
* [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) - Distributed inference framework with vLLM workers, aggregated or disaggregated prefill/decode (CUDA)

**Supported Backends:**
* [vLLM](https://github.com/vllm-project/vllm) - High-performance inference (GPU and Neuron)
* [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) - Optimized for NVIDIA GPUs
* Custom Python backends for embeddings

**Key Features:**
* Docker containers for all server/backend combinations
* Locust-based load testing with configurable concurrency
* Automatic model caching to EFS
* Hardware auto-detection (CUDA GPUs or Neuron devices)
* Performance metrics with latency, throughput, and error rates
* Optional deployment as [Amazon SageMaker endpoints](./gen-ai-inference-testing/sagemaker/) (vLLM on CUDA), tested with the same tools through an OpenAI-compatible proxy; serves models fine-tuned by the SageMaker training pipelines

### Generative AI Training Testing

The desktop provides four frameworks for fine-tuning LLMs with PEFT (LoRA) or full fine-tuning. See [Training Testing Guide](./gen-ai-training-testing/README.md) for complete documentation.

**Available Frameworks:**

| Framework | Key Features |
|-----------|---------------|
| [NeMo 2.0](./gen-ai-training-testing/nemo2/README.md) | Tensor/pipeline parallelism, Megatron-LM optimizations |
| [PyTorch Lightning](./gen-ai-training-testing/ptl/README.md) |  Full control, flexible callbacks |
| [Accelerate](./gen-ai-training-testing/accelerate/README.md) |  Simple API, minimal code |
| [Ray Train](./gen-ai-training-testing/ray_train/README.md) | Distributed orchestration, auto-recovery |

**Common Features:**
* Generalized HuggingFace dataset pipeline with flexible templates
* Multi-node, multi-GPU distributed training with FSDP
* LoRA and full fine-tuning support
* Automatic checkpoint conversion to HuggingFace format
* Comprehensive testing and evaluation scripts
* Optional runs as [Amazon SageMaker Pipelines](./gen-ai-training-testing/sagemaker/): each training flow (fine-tune → convert → test) as SageMaker training jobs with the same code, container and commands; data and checkpoints on FSx for Lustre if mounted, else S3
* Experiment tracking with `--tracking`: MLflow on an [Amazon SageMaker managed MLflow](https://docs.aws.amazon.com/sagemaker/latest/dg/mlflow.html) App (created on first use, artifacts in the desktop's S3 bucket), local MLflow (SQLite), TensorBoard or Weights & Biases; see [Monitoring and Logging](./gen-ai-training-testing/README.md#monitoring-and-logging)
* Docker containers for reproducibility

### Amazon SageMaker AI

The desktop is pre-configured for [Amazon SageMaker AI](https://aws.amazon.com/sagemaker-ai/): its instance role can
run SageMaker jobs and endpoints, and the desktop's S3 bucket (`desktop_s3_bucket`) holds their models, data and
checkpoints.

**Training:** [gen-ai-training-testing/sagemaker](./gen-ai-training-testing/sagemaker/) runs the training flows
(fine-tune → convert → test) as SageMaker Pipelines, with the same code, containers and commands as the local runs:

```bash
cd gen-ai-training-testing/sagemaker
python pipeline.py run examples/accelerate/qwen3-8b-sft/pipeline.yaml
python pipeline.py logs --follow
```

Steps share data and checkpoints through FSx for Lustre when the desktop mounts it (see
[Advanced Setup](#advanced-setup)), else through S3.

**Inference:** [gen-ai-inference-testing/sagemaker](./gen-ai-inference-testing/sagemaker/) deploys the inference
servers as SageMaker real-time endpoints and tests them with the same tools as local servers, through an
OpenAI-compatible proxy:

```bash
cd gen-ai-inference-testing/sagemaker
python endpoint.py deploy examples/openai_server-vllm/qwen3-8b.yaml
python endpoint.py bench my-sweep
python endpoint.py delete
```

## Managing the Desktop

### Stopping and Restarting

You can safely reboot, stop, and restart the desktop instance anytime. For the basic template, the instance is managed by an Auto Scaling Group. To stop the instance without it being replaced, set the ASG desired capacity to 0 in the EC2 Auto Scaling console. For the advanced template, EFS (and FSx for Lustre, if enabled) automatically remount on restart.

### Distributed Training

For distributed training workloads, launch a deep-learning cluster with EFA and Open MPI. See the [EFA Cluster Guide](EFA-CLUSTER.md).

### Deleting Resources

Delete CloudFormation stacks from the AWS console when no longer needed.

**What Gets Deleted:**
* EC2 instances
* EBS root volumes
* FSx for Lustre file-systems (if enabled, advanced template only)

**What Persists:**
* **EFS file-systems are NOT automatically deleted** (advanced template only)

## Advanced Setup

The advanced template provides full control over networking, storage, and security configuration. Use this if you need a custom VPC, EFS, FSx for Lustre, S3 bucket integration, or SSH access.

### Prerequisites (Advanced)

In addition to the [common prerequisites](#prerequisites):

1. **VPC and Subnets:** [Create a VPC](https://docs.aws.amazon.com/vpc/latest/userguide/create-vpc.html#create-vpc-only) or use an existing one. If needed, [create three public subnets](https://docs.aws.amazon.com/vpc/latest/userguide/create-subnets.html) in three different Availability Zones

2. **EC2 Key Pair:** [Create an EC2 key pair](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-key-pairs.html#prepare-key-pair) if you don't have one (needed for `KeyName` parameter)

3. **S3 Bucket:** [Create an S3 bucket](https://docs.aws.amazon.com/AmazonS3/latest/userguide/create-bucket-overview.html) in your selected region (can be empty initially)

4. **Get Your Public IP:** Use [AWS check ip](http://checkip.amazonaws.com/) to find your public IP address (needed for `DesktopAccessCIDR` parameter)

5. **Clone Repository:** Clone this repository to your laptop:
   ```bash
   git clone <repository-url>
   ```

### Launch the Desktop (Advanced)

Create a CloudFormation stack using the [deep-learning-ubuntu-desktop.yaml](deep-learning-ubuntu-desktop.yaml) template via:
* [AWS Management Console](https://docs.aws.amazon.com/AWSCloudFormation/latest/UserGuide/cfn-console-create-stack.html), or
* [AWS CLI](https://docs.aws.amazon.com/cli/latest/reference/cloudformation/create-stack.html)

See [Advanced Template Parameters](#advanced-template-parameters) for template inputs and [Advanced Template Stack Outputs](#advanced-template-stack-outputs) for outputs.

**Important:** The template creates [IAM](https://aws.amazon.com/iam/) resources:
* **Console:** Check "I acknowledge that AWS CloudFormation might create IAM resources" during review
* **CLI:** Use `--capabilities CAPABILITY_NAMED_IAM` flag

### Connect via SSH (Advanced)

1. Wait for stack status to show `CREATE_COMPLETE` in CloudFormation console
2. Find your desktop instance in EC2 console
3. [Connect via SSH](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/AccessingInstancesLinux.html) as user `ubuntu` using your key pair

**First-time Setup:**
* If you see `"Cloud init in progress! Logs: /var/log/cloud-init-output.log"`, disconnect and wait ~15 minutes. The desktop installs Amazon DCV server and reboots automatically.
* When you see `Deep Learning Desktop is Ready!`, set a password:
  ```bash
  sudo passwd ubuntu
  ```

**Troubleshooting:** The desktop uses EC2 [user-data](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/user-data.html) for automatic software installation. Check logs at `/var/log/cloud-init-output.log`. Most transient failures can be fixed by rebooting the instance.

### Connect via Amazon DCV Client (Advanced)

Follow the same [DCV client connection steps](#connect-via-amazon-dcv-client) as the basic template.

### Data Storage (Advanced)

**S3 Access:**
The desktop has access to your specified S3 bucket. Verify access:
```bash
aws s3 ls your-bucket-name
```
No output means the bucket is empty (normal). An error indicates access issues.

The bucket name is also exported as `desktop_s3_bucket` in `~/.bashrc` (next to `desktop_role_arn`, `desktop_sg_id`
and `desktop_subnet_id`), so tools on the desktop can find it; the training scripts' `--tracking sagemaker` stores
MLflow artifacts under `s3://$desktop_s3_bucket/mlflow`.

**Storage Options:**
* **[Amazon EBS](https://aws.amazon.com/ebs/):** Root volume (deleted when instance terminates)
* **[Amazon EFS](https://aws.amazon.com/efs/):** Mounted at `/home/ubuntu/efs` by default (persists after termination)
* **[Amazon FSx for Lustre](https://aws.amazon.com/fsx/):** Optional, mounted at `/home/ubuntu/fsx` by default (enable via `FSxForLustre` parameter)

**Important:** EBS volumes are deleted on termination. EFS file-systems persist.

### Advanced Template Parameters

| Parameter Name | Description |
| --- | ----------- |
| AWSUbuntuAMIType | **Required**. Selects the AMI type. |
| CapacityReservationId | *Optional*. EC2 capacity reservation ID. |
| DesktopAccessCIDR | Public IP CIDR range for desktop access. Use [AWS check ip](http://checkip.amazonaws.com/) to find your public IP address. Ignored if DesktopSecurityGroupId is specified. |
| DesktopHasPublicIpAddress | **Required**. Specify if desktop has a public IP address. Set to "true" unless you have AWS [VPN](https://aws.amazon.com/vpn/) or [DirectConnect](https://aws.amazon.com/directconnect) enabled. |
| DesktopInstanceType | **Required**. Amazon EC2 instance type. |
| DesktopSecurityGroupId | *Optional* advanced parameter. EC2 security group for desktop. Must allow ports 22 (SSH) and 8443 (DCV) from DesktopAccessCIDR, access to EFS and FSx for Lustre, and all traffic within the security group. Leave blank to auto-create. |
| DesktopVpcId | **Required**. Amazon VPC id. |
| DesktopVpcSubnetId | **Required**. Amazon VPC subnet. Must be public with Internet Gateway (for Internet access) or private with NAT gateway. |
| EBSOptimized | **Required**. Enable [network optimization for EBS](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ebs-optimized.html) (default is **true**). |
| EFSFileSystemId | *Optional* advanced parameter. Existing EFS file-system id with [network mount target](https://docs.aws.amazon.com/efs/latest/ug/how-it-works.html#how-it-works-ec2) accessible from DesktopVpcSubnetId. Use with DesktopSecurityGroupId. Leave blank to create new. |
| EFSMountPath | Absolute path where EFS file-system is mounted (default is `/home/ubuntu/efs`). |
| EbsVolumeSize | **Required**. Size of EBS volume (default is 500 GB). |
| EbsVolumeType | **Required**. [EBS volume type](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ebs-volume-types.html) (default is gp3). |
| FSxCapacity | *Optional*. Capacity of FSx for Lustre file-system in multiples of 1200 GB (default is 1200 GB). See FSxForLustre parameter. |
| FSxForLustre | *Optional*. Enable FSx for Lustre file-system (disabled by default). When enabled, automatically imports data from `s3://S3bucket/S3Import`. See S3Bucket and S3Import parameters. |
| FSxMountPath | FSx file-system mount path (default is `/home/ubuntu/fsx`). |
| KeyName | **Required**. EC2 key pair name for SSH access. You must have the private key. |
| S3Bucket | **Required**. S3 bucket name for data storage. May be empty at stack creation. Exported on the desktop as `desktop_s3_bucket`; also the artifact store for SageMaker managed MLflow (`--tracking sagemaker` in the training scripts). |
| S3Import | *Optional*. S3 import prefix for FSx file-system. See FSxForLustre parameter. |
| UbuntuAMIOverride | *Optional* advanced parameter to override the AMI. Leave blank to use default AMIs. See AWSUbuntuAMIType. |

### Advanced Template Stack Outputs

| Output | Description |
| --- | ----------- |
| Ami | AMI used for the desktop instance |
| VpcId | VPC ID |
| KeyPairName | EC2 key pair name |
| InstanceProfileArn | IAM instance profile ARN |
| SecurityGroupId | Desktop security group ID |
| EfsId | EFS file system ID |
| EfsMountPath | EFS mount path |
| FsxId | FSx file system ID (or "disabled") |
| FsxMountName | FSx mount name (or "disabled") |
| FsxMountPath | FSx mount path (or "disabled") |

## Security

See [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for more information.

## License

This project is licensed under the MIT-0 [License](./LICENSE).
