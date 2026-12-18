FROM python:3.14.0-slim
WORKDIR review
COPY code/ code/
COPY dataset_urls.txt inputs.json printed_values.json ./
RUN python -m pip install --no-cache-dir ./code
ENTRYPOINT ["follicle-review"]
