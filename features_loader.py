import os
import random
from os import path
import numpy as np
import torch
from torch.utils import data
from feature_extractor import read_features
from torch.utils.data.dataset import Dataset


class FeaturesLoader(data.Dataset):
    def __init__(self,
                 features_path,
                 annotation_path,
                 bucket_size=30):

        super(FeaturesLoader, self).__init__()
        self.features_path = features_path
        self.bucket_size = bucket_size
        # load video list
        self.state = 'Normal'
        self.features_list_normal, self.features_list_anomaly = FeaturesLoader._get_features_list(
            features_path=self.features_path,
            annotation_path=annotation_path)
        if not self.features_list_normal or not self.features_list_anomaly:
            raise ValueError("Training annotations must include normal and anomalous videos")

        self.normal_i, self.anomalous_i = 0, 0

        self.shuffle()

    def shuffle(self):
        self.features_list_anomaly = np.random.permutation(self.features_list_anomaly)
        self.features_list_normal = np.random.permutation(self.features_list_normal)

    def __len__(self):
        return self.bucket_size * 2

    def __getitem__(self, index):
        return self.get_feature(index)

    def get_existing_features(self):
        res = []
        for dir in os.listdir(self.features_path):
            dir = path.join(self.features_path, dir)
            if path.isdir(dir):
                for file in os.listdir(dir):
                    file_no_ext = file.split('.')[0]
                    res.append(path.join(dir, file_no_ext))
        return res

    def get_feature(self, index):
        if self.state == 'Normal':  # Load a normal video
            idx = random.randint(0, len(self.features_list_normal) - 1)
            feature_subpath = self.features_list_normal[idx]
            label = 0

        elif self.state == 'Anomalous':  # Load an anomalous video
            idx = random.randint(0, len(self.features_list_anomaly) - 1)
            feature_subpath = self.features_list_anomaly[idx]
            label = 1

        features = read_features(f"{feature_subpath}.txt")
        
        self.state = 'Anomalous' if self.state == 'Normal' else 'Normal'

        return features, label

    @staticmethod
    def _get_features_list(features_path, annotation_path):
        if not os.path.isdir(features_path):
            raise FileNotFoundError("Feature directory does not exist: {}".format(features_path))
        features_list_normal = []
        features_list_anomaly = []
        with open(annotation_path, 'r') as f:
            lines = f.read().splitlines(keepends=False)
            for line in lines:
                items = line.split()
                if not items:
                    continue
                file = items[0].split('.')[0]
                file = file.replace('/', os.sep)
                feature_path = os.path.join(features_path, file)
                if not os.path.isfile(feature_path + ".txt"):
                    raise FileNotFoundError("Feature file does not exist: {}.txt".format(feature_path))
                if 'Normal' in feature_path:
                    features_list_normal.append(feature_path)
                else:
                    features_list_anomaly.append(feature_path)

        return features_list_normal, features_list_anomaly


class FeaturesLoaderVal(data.Dataset):
    def __init__(self,
                 features_path,
                 annotation_path,):

        super(FeaturesLoaderVal, self).__init__()
        self.features_path = features_path
        # load video list
        self.state = 'Normal'
        self.features_list = FeaturesLoaderVal._get_features_list(
            features_path=features_path,
            annotation_path=annotation_path)
        if not self.features_list:
            raise ValueError("Validation annotations do not contain any videos")

    def __len__(self):
        return len(self.features_list)

    def __getitem__(self, index):
        return self.get_feature(index)

    def get_feature(self, index):
        feature_subpath, start_end_couples, length = self.features_list[index]
        features = read_features(f"{feature_subpath}.txt")
        return features, start_end_couples, length

    @staticmethod
    def _get_features_list(features_path, annotation_path):
        if not os.path.isdir(features_path):
            raise FileNotFoundError("Feature directory does not exist: {}".format(features_path))
        features_list = []
        with open(annotation_path, 'r') as f:
            lines = f.read().splitlines(keepends=False)
            for line in lines:
                start_end_couples = []
                items = line.split()
                if not items:
                    continue
                if len(items) < 6:
                    raise ValueError("Validation annotation must contain four frame boundaries")
                anomalies_frames = [int(x) for x in items[3:]]
                start_end_couples.append([anomalies_frames[0], anomalies_frames[1]])
                start_end_couples.append([anomalies_frames[2], anomalies_frames[3]])
                start_end_couples = torch.from_numpy(np.array(start_end_couples))
                file = items[0].split('.')[0]
                file = file.replace('/', os.sep)
                feature_path = os.path.join(features_path, file)
                if not os.path.isfile(feature_path + ".txt"):
                    raise FileNotFoundError("Feature file does not exist: {}.txt".format(feature_path))
                length = int(items[1])
                if length <= 0:
                    raise ValueError("Video length in validation annotations must be positive")

                features_list.append((feature_path, start_end_couples, length))

        return features_list


class FeaturesDatasetWrapper(Dataset):
    def __init__(self, features_path,
                 annotation_path,
                 bucket_size=30):
        self.dataset = FeaturesLoader(features_path,
                                      annotation_path,
                                      bucket_size)

    def __getitem__(self, index):
        item = self.dataset[index]
        return {'input': item[0], 'target': item[1]}

    def __len__(self):
        return len(self.dataset)
