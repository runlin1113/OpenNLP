FROM nvcr.io/nvidia/vllm:26.02-py3

RUN python -m pip install --no-deps \
    sentence-transformers==4.1.0 \
    scikit-learn==1.9.1 \
    scipy==1.18.1 \
    joblib==1.6.0 \
    threadpoolctl==3.8.0 \
    narwhals==2.29.0

WORKDIR /workspace
