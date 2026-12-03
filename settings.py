from pydantic_settings import BaseSettings,SettingsConfigDict


class SettingsClass(BaseSettings):
    model_config=SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8"
    )

    HF_TOKEN:str

    #Hugging Face Dataset:
    HF_DATASET:str="bingbangboom/exoplanet-transit-detection"

    #Light Curve Dataset Dir:
    LIGHT_CURVE_DIR:str="dataset/light_curve_dataset"

    #Class Labels:
    CLASS_LABELS:dict[str,int]={
        "NO_SIGNAL":0,
        "FALSE_POSITIVE":1,
        "PLANET":2
    }

    # Parent Directory For Storing Model Metrics Result:
    MODEL_METRICS_RESULT_DIR:str="model_metrics_result"

    # Parent Directory For Saving Model:
    SAVED_MODEL_DIR:str="saved_model"

    #Mission Labels:
    MISSION_LABELS:dict[str,str]={
        "KIC":"Kepler",
        "EPIC":"K2",
        "TIC":"TESS"
    }

    #INPUT IMG DIM:
    INPUT_IMG_DIM:list[int]=[1,256,1024]

    #Basic CNN Network Hyperparameters:
    CNN_NETWORK_HYPERPARAMS:dict[str,list|int]={
        "num_out_channels":[8,16,16,8],
        "kernel_sizes":[5,5,3,3],
        "pooling_sizes":[(2,4),(2,4),(2,2),(2,2)],
        "paddings":[1,1,1,1],
        "biases":[True,True,True,True],
        "linear_hidden_dim":256,
        "out_dim":3,
        "kaiming_initialization":True
    }

    #Model Training Hyperparameters:
    MODEL_TRAINING_HYPERPARAMS:dict={
        "num_epochs":10,
        "batch_size":64,
        "optimizer_type":"SGD",
        "learning_rate":0.001
    }


Settings=SettingsClass()