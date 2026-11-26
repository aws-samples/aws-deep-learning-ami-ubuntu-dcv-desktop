#!/bin/bash

scripts_dir="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
DIR=$scripts_dir/..

cd $DIR/containers/dynamo-vllm-cuda
docker buildx build -t dynamo-vllm:cuda .
