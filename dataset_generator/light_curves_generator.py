import os
from tqdm import tqdm
from dotenv import load_dotenv

import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset,Dataset,DatasetDict


load_dotenv()
HF_TOKEN=os.environ["HF_TOKEN"]
HUGGING_FACE_DATASET_NAME="bingbangboom/exoplanet-transit-detection"


class LightCurveGenerator:
    def __init__(
            self,
            dataset_name:str=HUGGING_FACE_DATASET_NAME,
            light_curve_dimensions:tuple[int,int]=(256,1024),
            dataset_dir_path:str="dataset/light_curve_dataset"
    ) -> None:
        self.dataset_name=dataset_name
        self.light_curve_dimensions=light_curve_dimensions

        self.dataset=self.load_hugging_face_data()

        self.dataset_dir_path=dataset_dir_path
        if not os.path.exists(self.dataset_dir_path):
            os.makedirs(self.dataset_dir_path,exist_ok=True)

    def load_hugging_face_data(self) -> DatasetDict:
        print(f"[INFO] Loading Hugging Face Dataset from: {self.dataset_name}")
        dataset=load_dataset(self.dataset_name,token=HF_TOKEN)
        print(f"[INFO] Hugging Face Dataset loaded successfully")

        return dataset

    def generate_light_curve(self,flux_data:list,filepath:str,dpi:float=100.0) -> bool:
        fig=None
        try:
            light_curve_height=self.light_curve_dimensions[0]
            light_curve_width=self.light_curve_dimensions[1]

            fig,ax=plt.subplots(
                figsize=(light_curve_width/dpi,light_curve_height/dpi),
                dpi=dpi
            )
            ax.scatter(
                np.arange(len(flux_data)),
                flux_data,
                s=0.15,
                color="black",
                alpha=0.8,
                marker="."
            )

            ax.set_facecolor("white")
            fig.patch.set_facecolor("white")
            ax.axis("off")

            plt.subplots_adjust(
                left=0,
                right=1,
                top=1,
                bottom=0
            )

            plt.savefig(
                filepath,
                dpi=dpi,
                facecolor="white",
                pad_inches=0
            )

            return True

        except Exception as e:
            print("Exception encountered while generating light curve!!!")
            print(f"Exception encountered: {e}")

            return False

        finally:
            if fig is not None:
                plt.close(fig)


    @staticmethod
    def gather_flux_data(dataset:Dataset,class_label:str) -> tuple[list,list]:
        filtered_dataset=dataset.filter(
            lambda x: x["disposition"]==class_label
        )
        filtered_dataset=filtered_dataset.map(
            lambda x: {
                "flux_numpy":np.frombuffer(x["flux_raw"],dtype="float32")
            }
        )

        star_ids=filtered_dataset["star_id"]
        flux_dataset=filtered_dataset["flux_numpy"]

        star_ids=list(star_ids)
        flux_dataset=list(flux_dataset)
        return star_ids,flux_dataset


    def generate_light_curves_per_split(self,split_name:str) -> None:
        split_dataset=self.dataset[split_name]

        parent_directory=os.path.join(self.dataset_dir_path,split_name)
        if not os.path.exists(parent_directory):
            os.makedirs(parent_directory,exist_ok=True)


        print(50*"-")
        print(f"[START] Generating Light Curves Dataset For {split_name} Split.")
        class_label=["PLANET","FALSE_POSITIVE","NO_SIGNAL"]
        num_instances_per_label=[]
        for class_name in class_label:
            print(f"[INFO] Generating Light Curves For {class_name}.")
            directory=os.path.join(parent_directory,class_name)
            if not os.path.exists(directory):
                os.makedirs(directory,exist_ok=True)

            star_ids,flux_data=self.gather_flux_data(
                dataset=split_dataset,
                class_label=class_name
            )
            filenames=[f"{ids}.jpg" for ids in star_ids]
            filenames=[os.path.join(directory,f_name) for f_name in filenames]
            result=[]
            for (flux,filename) in tqdm(zip(flux_data,filenames),total=len(filenames)):
                r=self.generate_light_curve(flux_data=flux,filepath=filename)
                result.append(r)

            num_inst=sum(result)
            print(f"[INFO] Created {num_inst} Light Curves Of {class_name} Class For {split_name} Split.")
            num_instances_per_label.append(num_inst)

        print(f"[INFO] Number of Light Curves Generated for {split_name} Split: {sum(num_instances_per_label)}")

        print(f"[END] Generating Light Curves Dataset For {split_name} Split.")
        print(50 * "-")



    def generate(self) -> None:
        print(f"[INFO] Generating Light Curves Dataset.")

        data_splits=["train","validation","test"]
        for split in data_splits:
            self.generate_light_curves_per_split(split_name=split)

        print(f"[INFO] Light Curve Dataset Generated Successfully.")





if __name__=="__main__":
    light_curve_gen=LightCurveGenerator()
    light_curve_gen.generate()
