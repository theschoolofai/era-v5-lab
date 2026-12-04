# ERA GPU node AMI

Scripts that build an AMI with CUDA, PyTorch and the pinned training libraries preinstalled, so a GPU node is ready within 3 minutes of launch.

| File              | Purpose                                                                          |
|-------------------|----------------------------------------------------------------------------------|
| `launch-ec2.sh`   | Builds the AMI. This is the main script.                                         |
| `prepare-ami.sh`  | Runs on the build instance as user data. `launch-ec2.sh` injects it, so you don't run it yourself. |
| `launch-time.sh`  | Optional check. Launches a node from the AMI and prints how long it took to be ready. |

## How the AMI is built

1. `launch-ec2.sh` starts a one-time spot instance from the latest Deep Learning Base AMI (Single CUDA, Ubuntu 24.04), or from `AMI_ID` if set. The root volume is enlarged to `DISK_GB`.
2. On the instance, `prepare-ami.sh` clones `GITHUB_REPO` and builds the Docker image from `DOCKER_DIR`:
   - CUDA 13.0 with cuDNN, and Python 3.12.
   - PyTorch from the CUDA 13.0 wheel index.
   - The libraries pinned in `requirements-pinned.txt`.
3. It runs a multi-GPU NCCL test inside the image and prints `PREPARE_AMI_RESULT=SUCCESS` or `FAILED` to the console.
4. `launch-ec2.sh` reads the marker from the console output, saves the console log to `LOG_DIR`, and terminates the instance (spot instances cannot be stopped).
5. It snapshots the root volume, registers an AMI named `era-v5-YYYYMMDDHHMM-<instance type>`, deletes the volume, and prints the AMI ID on stdout.

Build on the same instance type that nodes will run on. Caches warmed during the build, such as Triton, are specific to the GPU architecture.

## Prerequisites

- AWS CLI, configured with permission to launch and terminate instances, create snapshots, register and delete images and volumes, read console output, and read SSM parameters.
- The instance type must be available as spot capacity in the region.
- The host needs an NVIDIA driver and the NVIDIA container toolkit. The Deep Learning Base AMI includes both.

## Repository layout expected by the build

`DOCKER_DIR` is the repo-relative directory that holds:

- `Dockerfile`
- `requirements-pinned.txt`
- `nccl_test.py`

The parent of `DOCKER_DIR` is copied into the image as the `v5prod` tree. Sample repository: https://github.com/uz9ai/era-docker (`DOCKER_DIR=docker`).

If the final tree structure differs, a **minor** change to a `COPY` path in the Dockerfile may be needed.

## Usage

```bash
AWS_REGION=<region> \
INSTANCE_TYPE=<instance-type> \
GITHUB_REPO=https://github.com/uz9ai/era-docker \
DOCKER_DIR=docker \
./launch-ec2.sh
```

Capture the AMI ID:

```bash
AMI=$(AWS_REGION=<region> INSTANCE_TYPE=<instance-type> \
      GITHUB_REPO=https://github.com/uz9ai/era-docker DOCKER_DIR=docker ./launch-ec2.sh)
```

Progress is logged to stderr. The build takes about 55 minutes, mostly the snapshot.

### Settings

All settings are environment variables.

| Variable           | Default                          | Description                                                       |
|--------------------|----------------------------------|-------------------------------------------------------------------|
| `INSTANCE_TYPE`    | required                         | Target GPU instance type.                                         |
| `GITHUB_REPO`      | required                         | Repository to clone on the build instance.                        |
| `DOCKER_DIR`       | required                         | Directory in the repo that holds the Dockerfile.                  |
| `AWS_REGION`       | `AWS_DEFAULT_REGION`, then `aws configure get region` | Region to build in.                          |
| `AMI_ID`           | latest Deep Learning Base AMI    | Base AMI.                                                         |
| `DISK_GB`          | `70`                             | Root volume size in GB (the base AMI has 35 GB).                  |
| `WAIT`             | `1`                              | `1` waits for the snapshot. `0` exits when it starts.             |
| `POLL_INTERVAL`    | `30`                             | Seconds between status checks.                                    |
| `PREP_TIMEOUT`     | `7200`                           | Maximum seconds to wait for the build result.                     |
| `SNAPSHOT_TIMEOUT` | `3600`                           | Maximum seconds to wait for the snapshot.                         |
| `STATE_FILE`       | `./prepare-ami.state`            | Progress file used to resume.                                     |
| `LOG_DIR`          | `./logs`                         | Where the build instance's console output is saved.               |
| `USER_DATA_SCRIPT` | `prepare-ami.sh` next to the script | Script run on the build instance.                              |

### Resuming and failures

- The state file records progress. Rerunning the script resumes at the last completed step: launch, snapshot, then AMI registration.
- With `WAIT=0`, the first run exits once the snapshot starts. Rerun it later to report the snapshot status, and to register the AMI when the snapshot is complete.
- If the build fails, the instance is left running. Inspect `/var/log/prepare-ami.log` on it and the console log in `LOG_DIR`. Then terminate the instance, delete its root volume and delete the state file to start over.
- If the spot instance is interrupted, the root volume is kept. Delete it and the state file to start over.
- When a run completes, the state file is archived as `<STATE_FILE>.<timestamp>.bak` and includes the AMI ID.

## Check launch time (optional)

`launch-time.sh` starts a spot instance from the AMI, waits for SSH, runs `docker images`, prints the elapsed time at each step, and terminates the instance on exit.

```bash
REGION=<region> \
KEY_NAME=<key-pair-name> \
SG_ID=<security-group-id> \
AMI_ID=<prepared-ami-id> \
INSTANCE_TYPE=<instance-type> \
./launch-time.sh
```

All five variables are required. The private key must be at `~/.ssh/<key-pair-name>.pem`. The SSH user is `ubuntu`.

In the reference run, SSH was reachable 76 s after the launch call and `docker images` finished at 110 s.

## Cost

Both `launch-ec2.sh` and `launch-time.sh` start billable spot instances, and the AMI keeps an EBS snapshot. Delete AMIs and snapshots you no longer need.
