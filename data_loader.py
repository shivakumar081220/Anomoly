import os

import torch.utils.data as data
from torchvision.datasets.video_utils import VideoClips


SUPPORTED_VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".mpeg", ".mpeg4", ".mpg"}


class VideoIter(data.Dataset):
    def __init__(self,
                 clip_length,
                 frame_stride,
                 dataset_path=None,
                 video_transform=None,
                 return_label=False):
        super(VideoIter, self).__init__()
        # video clip properties
        self.frames_stride = frame_stride
        self.total_clip_length_in_frames = clip_length * frame_stride
        self.video_transform = video_transform

        # IO
        self.dataset_path = dataset_path
        self.video_list = self._get_video_list(dataset_path=self.dataset_path)
        self.return_label = return_label

        # data loading
        self.video_clips = VideoClips(video_paths=self.video_list,
                                      clip_length_in_frames=self.total_clip_length_in_frames,
                                      frames_between_clips=self.total_clip_length_in_frames, )
        #
        # if os.path.exists('video_clips.file'):
        #     with open('video_clips.file', 'rb') as fp:
        #         self.video_clips = pickle.load(fp)
        # else:
        #     self.video_clips = VideoClips(video_paths=self.video_list,
        #                                   clip_length_in_frames=self.total_clip_length_in_frames,
        #                                   frames_between_clips=self.total_clip_length_in_frames,)
        #
        # if not os.path.exists('video_clips.file'):
        #     with open('video_clips.file', 'wb') as fp:
        #         pickle.dump(self.video_clips, fp, protocol=pickle.HIGHEST_PROTOCOL)

    @property
    def video_count(self):
        return len(self.video_list)

    def getitem_from_raw_video(self, idx):
        video, _, _, _ = self.video_clips.get_clip(idx)
        video_idx, clip_idx = self.video_clips.get_clip_location(idx)
        video_path = self.video_clips.video_paths[video_idx]
        in_clip_frames = list(range(0, self.total_clip_length_in_frames, self.frames_stride))
        video = video[in_clip_frames]
        if self.video_transform is not None:
            video = self.video_transform(video)

        dir, file = video_path.split(os.sep)[-2:]
        file = file.split('.')[0]

        if self.return_label:
            label = 0 if "Normal" in video_path else 1
            return video, label, clip_idx, dir, file

        return video, clip_idx, dir, file

    def __len__(self):
        return len(self.video_clips)

    def __getitem__(self, index):
        return self.getitem_from_raw_video(index)

    def _get_video_list(self, dataset_path):
        # features_path = r'anomaly_features'
        # existing_features = np.concatenate(
        #     [[file.split('.')[0] for file in files] for path, subdirs, files in os.walk(features_path)])
        # print(len(existing_features))
        if not dataset_path or not os.path.exists(dataset_path):
            raise FileNotFoundError("Video dataset path does not exist: {}".format(dataset_path))
        vid_list = []
        for path, subdirs, files in os.walk(dataset_path):
            for name in files:
                if os.path.splitext(name)[1].lower() not in SUPPORTED_VIDEO_EXTENSIONS:
                    continue
                vid_list.append(os.path.join(path, name))

        if not vid_list:
            raise ValueError("No supported video files found under: {}".format(dataset_path))
        return vid_list


class SingleVideoIter(VideoIter):
    def __init__(self,
                 clip_length,
                 frame_stride,
                 video_path,
                 video_transform=None,
                 return_label=False):
        super(SingleVideoIter, self).__init__(clip_length, frame_stride, video_path, video_transform, return_label)

    def _get_video_list(self, dataset_path):
        if not os.path.isfile(dataset_path):
            raise FileNotFoundError("Video file does not exist: {}".format(dataset_path))
        return [dataset_path]

    def __getitem__(self, idx):
        video, _, _, _ = self.video_clips.get_clip(idx)
        in_clip_frames = list(range(0, self.total_clip_length_in_frames, self.frames_stride))
        video = video[in_clip_frames]
        if self.video_transform is not None:
            video = self.video_transform(video)

        return video