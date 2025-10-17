<div align="center">
<h1>NXNSMamba </h1>


## Environment Setup 

- Create python environment
  - `conda create -n NXNSMamba python=3.10.13`
  - `conda activate NXNSMamba`
- Install PyTorch 2.1.1+cu121 (we conduct experiments on this version)
  - `pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121`
- Install Mamba 1.1.1
  - `cd mamba-1p1p1`
  - `pip install -e .`
- Install other dependent libraries
  - `pip install -r requirements.txt`

## Data Preparation

### Download our processed datasets

For simplicity, you are welcome to download our processed datasets on which our experiments are conducted from [google drive](https://drive.google.com/drive/folders/1C1urXBhk09V7Z80Kk5JYuP7QeXiedUIl?usp=sharing).

Each dataset is organized into the following structure:

```text
.
|-- train
|   |-- Category 1
|   |   |-- Sample 1
|   |   |-- Sample 2
|   |   |-- ...
|   |   `-- Sample M
|   |-- Category 2
|   |-- ...
|   `-- Catergory N
|-- test
`-- valid
```

