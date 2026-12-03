import os
import argparse
from tqdm import tqdm
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader


from dataset_loader.light_curve_dataset import LightCurveDataset
from model_architectures.basic_cnn.basic_cnn_network import BasicCnnNetwork

from settings import Settings

METRICS_LOSS_INDEX=0
METRICS_LABEL_INDEX=1
METRICS_PRED_INDEX=2


class ModelTrainer:
    def __init__(
            self,
            model_type:str,
            num_epochs:int=Settings.MODEL_TRAINING_HYPERPARAMS["num_epochs"],
            batch_size:int=Settings.MODEL_TRAINING_HYPERPARAMS["batch_size"],
            optimizer_type:str=Settings.MODEL_TRAINING_HYPERPARAMS["optimizer_type"],
            learning_rate=Settings.MODEL_TRAINING_HYPERPARAMS["learning_rate"],
            model_metrics_result_dir=Settings.MODEL_METRICS_RESULT_DIR,
            model_saving_dir=Settings.SAVED_MODEL_DIR

    ):
        self.model_type=model_type
        self.num_epochs=num_epochs
        self.batch_size=batch_size
        self.optimizer_type=optimizer_type
        self.learning_rate=learning_rate

        self.model_metrics_result_dir=os.path.join(
            model_metrics_result_dir,
            self.model_type
        )
        if not os.path.exists(self.model_metrics_result_dir):
            os.makedirs(self.model_metrics_result_dir,exist_ok=True)

        self.model_saving_dir=model_saving_dir
        if not os.path.exists(self.model_saving_dir):
            os.makedirs(self.model_saving_dir,exist_ok=True)



        self.device="cuda" if torch.cuda.is_available() else "cpu"

        if self.model_type=="basic_cnn_network":
            self.model=BasicCnnNetwork()
            self.model=self.model.to(self.device)

        if self.optimizer_type=="SGD":
            self.optimizer=optim.SGD(
                self.model.parameters(),
                lr=self.learning_rate
            )

        self.loss_fn=nn.CrossEntropyLoss(reduction="none")

        self.train_dataset=LightCurveDataset(split_name="train")
        self.val_dataset=LightCurveDataset(split_name="validation")

        self.train_dataset_loader=DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )
        self.val_dataset_loader=DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )


    def get_dataset_info(self):
        print(f"Number of Training Instances: {len(self.train_dataset)}")
        print(f"Number of Validation Instances: {len(self.val_dataset)}")
        print(f"Prediction Classes: {list(Settings.CLASS_LABELS.keys())}")


    def get_model_info(self):
        numel_list=[p.numel() for p in self.model.parameters()]
        num_params=sum(numel_list)
        model_size=(num_params*4)/10**3

        print(f"Model Name: {self.model_type}")
        print(f"Number of Parameters: {num_params}")
        print(f"Model Size (In KB): {model_size:.2f}")


    def get_training_hyperparams_info(self):
        print(f"Number of Epochs: {self.num_epochs}")
        print(f"Batch Size: {self.batch_size}")
        print(f"Optimizer: {self.optimizer_type}")
        print(f"Learning Rate: {self.learning_rate}")


    def compute_batch_loss(self,batch_index,batch_data,metrics_data):
        star_id,mission,light_curve_data,class_label=batch_data

        light_curve_data=light_curve_data.to(device=self.device)
        class_label=class_label.to(device=self.device)

        model_logits=self.model(light_curve_data)
        loss=self.loss_fn(model_logits,class_label)

        model_predictions_prob=nn.Softmax(dim=1)(model_logits)
        _,model_predictions=torch.max(model_predictions_prob,dim=1)

        start_index=batch_index*self.batch_size
        end_index=start_index+class_label.size(0)

        metrics_data[METRICS_LOSS_INDEX,start_index:end_index]=loss.detach()
        metrics_data[METRICS_LABEL_INDEX,start_index:end_index]=class_label.detach()
        metrics_data[METRICS_PRED_INDEX,start_index:end_index]=model_predictions.detach()

        loss_mean=loss.mean()
        return loss_mean



    def train(self):
        print(25* "-","*Dataset Information*",25*"-")
        self.get_dataset_info()
        print("\n")


        print(25*"-","*Model Information*",25*"-")
        self.get_model_info()
        print("\n")

        print(25*"-","*Training Information*",25*"-")
        self.get_training_hyperparams_info()
        print("\n")

        print(25*"-","*Training Start*",25*"-")
        train_metrics_per_epoch=[]
        val_metrics_per_epoch=[]
        for epoch in range(self.num_epochs):
            train_metrics_data=torch.zeros(3,len(self.train_dataset))
            val_metrics_data=torch.zeros(3,len(self.val_dataset))
            for batch_index,batch_data in enumerate(tqdm(self.train_dataset_loader,total=len(self.train_dataset_loader))):
                self.model.train()
                self.optimizer.zero_grad()

                loss=self.compute_batch_loss(
                    batch_index=batch_index,
                    batch_data=batch_data,
                    metrics_data=train_metrics_data
                )

                loss.backward()
                self.optimizer.step()

            self.perform_validation(val_metrics=val_metrics_data)

            train_metrics=self.compute_per_epoch_metrics(metrics_data=train_metrics_data)
            val_metrics=self.compute_per_epoch_metrics(metrics_data=val_metrics_data)

            train_metrics_per_epoch.append(train_metrics)
            val_metrics_per_epoch.append(val_metrics)

            print(f"Epoch: [{epoch+1}/{self.num_epochs}]")
            print("Training Metrics: ")
            print(f"Loss: {train_metrics['loss']:.4f}")
            print(f"Accuracy: {train_metrics['accuracy']:.3f}")

            print(f"Precision[NO SIGNAL]: {train_metrics['precision_of_no_signal_class']:.3f}")
            print(f"Precision[FALSE POSITIVE]: {train_metrics['precision_of_false_positive_class']:.3f}")
            print(f"Precision[PLANET]: {train_metrics['precision_of_planet_class']:.3f}")

            print(f"Recall[NO SIGNAL]: {train_metrics['recall_of_no_signal_class']:.3f}")
            print(f"Recall[FALSE POSITIVE]: {train_metrics['recall_of_false_positive_class']:.3f}")
            print(f"Recall[PLANET]: {train_metrics['recall_of_planet_class']:.3f}")

            print(f"F1_SCORE[NO SIGNAL]: {train_metrics['f1_score_of_no_signal_class']:.3f}")
            print(f"F1_SCORE[FALSE POSITIVE]: {train_metrics['f1_score_of_false_positive_class']:.3f}")
            print(f"F1_SCORE[PLANET]: {train_metrics['f1_score_of_planet_class']:.3f}")

            print("\n")
            print("Validation Metrics:")
            print(f"Loss: {val_metrics['loss']:.4f}")
            print(f"Accuracy: {val_metrics['accuracy']:.3f}")

            print(f"Precision[NO SIGNAL]: {val_metrics['precision_of_no_signal_class']:.3f}")
            print(f"Precision[FALSE POSITIVE]: {val_metrics['precision_of_false_positive_class']:.3f}")
            print(f"Precision[PLANET]: {val_metrics['precision_of_planet_class']:.3f}")

            print(f"Recall[NO SIGNAL]: {val_metrics['recall_of_no_signal_class']:.3f}")
            print(f"Recall[FALSE POSITIVE]: {val_metrics['recall_of_false_positive_class']:.3f}")
            print(f"Recall[PLANET]: {val_metrics['recall_of_planet_class']:.3f}")

            print(f"F1_SCORE[NO SIGNAL]: {val_metrics['f1_score_of_no_signal_class']:.3f}")
            print(f"F1_SCORE[FALSE POSITIVE]: {val_metrics['f1_score_of_false_positive_class']:.3f}")
            print(f"F1_SCORE[PLANET]: {val_metrics['f1_score_of_planet_class']:.3f}")

            print(50*"-")

        self.save_results(metrics_data=train_metrics_per_epoch,split_name="train")
        self.save_results(metrics_data=val_metrics_per_epoch,split_name="validation")

        print(25 * "-", "*Training END*", 25 * "-")
        self.save_model()


    def perform_validation(self,val_metrics):
        self.model.eval()
        with torch.no_grad():
            for batch_index,batch_data in enumerate(tqdm(self.val_dataset_loader,total=len(self.val_dataset_loader))):
                _=self.compute_batch_loss(
                    batch_index=batch_index,
                    batch_data=batch_data,
                    metrics_data=val_metrics
                )


    @staticmethod
    def compute_per_epoch_metrics(metrics_data):
        def compute_precision_and_recall(label,predictions,cls):
            true_pos_mask=(label==cls) & (predictions==cls)
            mask_for_pred_eq_cls=(predictions==cls)
            mask_for_num_class_label=(label==cls)

            precision=int(true_pos_mask.sum())/int(mask_for_pred_eq_cls.sum())
            recall=int(true_pos_mask.sum()) / int(mask_for_num_class_label.sum())

            return precision,recall



        def compute_f1_score(precision,recall):
            f1_score=2*(precision*recall)/(precision+recall)
            return f1_score


        loss=metrics_data[METRICS_LOSS_INDEX]
        label=metrics_data[METRICS_LABEL_INDEX]
        predictions=metrics_data[METRICS_PRED_INDEX]

        epoch_loss=loss.mean()

        acc_mask=(label==predictions)
        epoch_accuracy=int(acc_mask.sum())/metrics_data.size(1)


        no_signal_class_precision,no_signal_class_recall=compute_precision_and_recall(
            label=label,
            predictions=predictions,
            cls=0
        )
        no_signal_class_f1_score=compute_f1_score(
            precision=no_signal_class_precision,
            recall=no_signal_class_recall
        )

        false_positive_class_precision,false_positive_class_recall= compute_precision_and_recall(
            label=label,
            predictions=predictions,
            cls=1
        )
        false_positive_class_f1_score=compute_f1_score(
            precision=false_positive_class_precision,
            recall=false_positive_class_recall
        )


        planet_class_precision,planet_class_recall=compute_precision_and_recall(
            label=label,
            predictions=predictions,
            cls=0
        )
        planet_class_f1_score=compute_f1_score(
            precision=planet_class_precision,
            recall=planet_class_recall
        )

        metrics={
            "loss":epoch_loss,
            "accuracy":epoch_accuracy,
            "precision_of_no_signal_class":no_signal_class_precision,
            "precision_of_false_positive_class":false_positive_class_precision,
            "precision_of_planet_class":planet_class_precision,
            "recall_of_no_signal_class":no_signal_class_recall,
            "recall_of_false_positive_clas":false_positive_class_recall,
            "recall_of_planet_class":planet_class_recall,
            "f1_score_of_no_signal_class":no_signal_class_f1_score,
            "f1_score_of_false_positive_class":false_positive_class_f1_score,
            "f1_score_of_planet_class":planet_class_f1_score
        }

        return metrics

    def save_results(self,metrics_data:list,split_name:str):
        result_path=os.path.join(
            self.model_metrics_result_dir,
            split_name+".csv"
        )

        result_dataset=pd.DataFrame(metrics_data)
        result_dataset.to_csv(result_path,index=False)

        print(f"{split_name.capitalize()} Results Saved At: {result_path}")


    def save_model(self):
        model_path=os.path.join(
            self.model_saving_dir,
            f"{self.model_type}_epochs_{self.num_epochs}.pt"
        )
        torch.save(self.model.state_dict(),model_path)

        print(f"{self.model_type} Model Saved Successfully at: {model_path}")



if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--model_type",type=str,default="basic_cnn_network")
    parser.add_argument("--epochs",type=int,default=Settings.MODEL_TRAINING_HYPERPARAMS["num_epochs"])
    parser.add_argument("--batch_size",type=int,default=Settings.MODEL_TRAINING_HYPERPARAMS["batch_size"])
    parser.add_argument("--optimizer_type",type=str,default=Settings.MODEL_TRAINING_HYPERPARAMS["optimizer_type"])
    parser.add_argument("--lr",type=float,default=Settings.MODEL_TRAINING_HYPERPARAMS["learning_rate"])
    args=parser.parse_args()

    model_trainer=ModelTrainer(
        model_type=args.model_type,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        optimizer_type=args.optimizer_type,
        learning_rate=args.lr
    )

    model_trainer.train()



