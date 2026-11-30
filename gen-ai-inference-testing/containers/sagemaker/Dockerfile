# SageMaker hosting layer on top of an inference server image (openai_server-vllm:cuda), used by
# sagemaker/endpoint.py. The server image already meets SageMaker's container contract: nginx listens on 8080 and
# vLLM serves /ping and /invocations. What it lacks outside docker compose is the run script, which launch.sh mounts
# from $HOME/scripts; this layer bakes it in and starts it the way SageMaker runs a container ("docker run <image>
# serve"), with the model that SageMaker copies to /opt/ml/model.
#
#   docker buildx build --build-arg BASE_IMAGE=openai_server-vllm:cuda -t <tag> -f Dockerfile <context with
#     run.sh and sagemaker-serve>
ARG BASE_IMAGE=openai_server-vllm:cuda
FROM ${BASE_IMAGE}

COPY run.sh /scripts/run.sh
COPY sagemaker-serve /usr/local/bin/sagemaker-serve
RUN chmod 755 /scripts/run.sh /usr/local/bin/sagemaker-serve && mkdir -p /snapshots

ENTRYPOINT ["/usr/local/bin/sagemaker-serve"]
