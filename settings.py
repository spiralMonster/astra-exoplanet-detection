from pydantic_settings import BaseSettings,SettingsConfigDict


class SettingsClass(BaseSettings):
    model_config=SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8"
    )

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

    #Mission Labels:
    MISSION_LABELS:dict[str,str]={
        "KIC":"Kepler",
        "EPIC":"K2",
        "TIC":"TESS"
    }


Settings=SettingsClass()