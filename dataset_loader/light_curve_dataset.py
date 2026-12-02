from copy import copy
import torch
from torch.utils.data import Dataset
from settings import Settings

from light_curve_loader import load_light_curve
from light_curve_info_generator import LightCurveInfoGenerator

class LightCurveDataset(Dataset):
    def __init__(
            self,
            split_name:str,
            star_id:str|None=None,
            light_curve_dataset_dir:str=Settings.LIGHT_CURVE_DIR
    ):
        super(LightCurveDataset,self).__init__()

        self.split_name=split_name
        self.star_id=star_id
        self.light_curve_dataset_dir=light_curve_dataset_dir

        light_curve_info_gen=LightCurveInfoGenerator(
            light_curve_dir=self.light_curve_dataset_dir,
            split=self.split_name
        )

        self.light_curve_info_list=copy(light_curve_info_gen.get_info())

        if self.star_id:
            self.light_curve_info_list=[
                x for x in self.light_curve_info_list if x.star_id==self.star_id
            ]


    def __len__(self):
        length=len(self.light_curve_info_list)
        return length

    def __getitem__(self,item):
        tup=self.light_curve_info_list[item]

        star_id=tup.star_id
        mission=tup.mission
        light_curve_filename=tup.light_curve_filename
        class_label=tup.class_label

        light_curve=load_light_curve(filepath=light_curve_filename)
        class_label=torch.tensor([class_label],dtype=torch.long)

        return (
            star_id,
            mission,
            light_curve,
            class_label
        )


