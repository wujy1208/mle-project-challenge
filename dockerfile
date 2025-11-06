FROM continuumio/miniconda3:latest

WORKDIR /app

COPY conda_environment.yml .

RUN conda env create -f conda_environment.yml

RUN echo "source activate housing" > ~/.bashrc
ENV PATH="/opt/conda/envs/housing/bin:$PATH"

COPY . .

EXPOSE 6000

RUN /bin/bash -c "source activate housing"

CMD ["python", "deployment_service.py"]