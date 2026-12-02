import os
import random
import functools
from collections import namedtuple

from settings import Settings

CLASS_LABELS=Settings.CLASS_LABELS
MISSION_LABELS=Settings.MISSION_LABELS

LightCurveInfoTuple=namedtuple(
    "LightCurveInfoTuple",
    ["star_id","mission","light_curve_filename","class_label"]
)


class LightCurveInfoGenerator:
    def __init__(self,light_curve_dir:str,split:str) -> None:
        self.light_curve_dir=light_curve_dir
        self.split=split

        self.parent_dir=os.path.join(self.light_curve_dir,self.split)


    def get_info_by_class_label(self,class_name:str)-> list[LightCurveInfoTuple]:
        info_list=[]
        class_label=CLASS_LABELS[class_name]
        directory=os.path.join(self.parent_dir,class_name)

        filenames=os.listdir(directory)
        for f_name in filenames:
            if f_name.endswith(".jpg"):
                star_id=f_name.split(".")[0]
                mission=star_id.split("_")[0]
                mission=MISSION_LABELS[mission]

                light_curve_filename=os.path.join(directory,f_name)
                tup=LightCurveInfoTuple(
                    star_id=star_id,
                    mission=mission,
                    light_curve_filename=light_curve_filename,
                    class_label=class_label
                )

                info_list.append(tup)


        return info_list


    @functools.lru_cache(1)
    def get_info(self)-> list[LightCurveInfoTuple]:
        info_list=[]

        for class_name in CLASS_LABELS.keys():
            class_info_list=self.get_info_by_class_label(class_name=class_name)
            info_list.extend(class_info_list)

        random.shuffle(info_list)
        return info_list



