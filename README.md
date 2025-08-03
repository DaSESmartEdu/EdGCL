# EdGCL: Disentangling Social and Cognitive Homophily in Graph-based Educational Recommender Systems
## Environments
* scipy==1.13.1
* numpy==1.26.4
* torch==2.4.0+cu121
* torch_scatter==2.1.2+pt24cu121
* torch-geometric==2.6.1

## Code Structure
```
EdGCL
├── data.zip # datasets
├── model
│   ├── gt_base.py
│   ├── gt_hetero.py
│   ├── model.py
|   ├── tokenizer_base.py
|   ├── tokenizer_hetero.py
|   ├── transformer_layer.py
│   └── utils.py
├── early_stops.py
├── global_utils.py
├── metric.py
├── README.md
└── run.py
```

## Dataset
We provide the dataset to validate the effectiveness of our method.

## Train and Test
Please unzip the dataset before running the code.
```
unzip data.zip
```

Then, run the model using the following command.
```
python run.py -d mooper -hop 5 -cog_reg 0.05 -lp_reg 0.1 -ssl_reg=1e-4
```
