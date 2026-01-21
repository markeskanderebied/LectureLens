import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import cv2
from math import ceil
from itertools import product as product
import torchvision.models._utils as _utils

# ==========================================
# 1. CONFIGURATION & HELPERS
# ==========================================

class Config:
    RETINA_CFG = {
        'name': 'mobilenet0.25',
        'min_sizes': [[16, 32], [64, 128], [256, 512]],
        'steps': [8, 16, 32],
        'variance': [0.1, 0.2],
        'clip': False,
        'loc_weight': 2.0,
        'gpu_train': False,
        'batch_size': 32,
        'ngpu': 1,
        'epoch': 250,
        'decay1': 190,
        'decay2': 220,
        'image_size': 640,
        'pretrain': False,
        'return_layers': {'stage1': 1, 'stage2': 2, 'stage3': 3},
        'in_channel': 32,
        'out_channel': 64
    }

# --- Detection Logic (NMS, Decode, PriorBox) ---
def py_cpu_nms(dets, thresh):
    x1 = dets[:, 0]; y1 = dets[:, 1]; x2 = dets[:, 2]; y2 = dets[:, 3]
    scores = dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1); h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep

def decode(loc, priors, variances):
    boxes = torch.cat((
        priors[:, :2] + loc[:, :2] * variances[0] * priors[:, 2:],
        priors[:, 2:] * torch.exp(loc[:, 2:] * variances[1])), 1)
    boxes[:, :2] -= boxes[:, 2:] / 2
    boxes[:, 2:] += boxes[:, :2]
    return boxes

def decode_landm(pre, priors, variances):
    landms = torch.cat((priors[:, :2] + pre[:, :2] * variances[0] * priors[:, 2:],
                        priors[:, :2] + pre[:, 2:4] * variances[0] * priors[:, 2:],
                        priors[:, :2] + pre[:, 4:6] * variances[0] * priors[:, 2:],
                        priors[:, :2] + pre[:, 6:8] * variances[0] * priors[:, 2:],
                        priors[:, :2] + pre[:, 8:10] * variances[0] * priors[:, 2:],
                        ), dim=1)
    return landms

class PriorBox(object):
    def __init__(self, cfg, image_size=None):
        super(PriorBox, self).__init__()
        self.min_sizes = cfg['min_sizes']; self.steps = cfg['steps']
        self.clip = cfg['clip']; self.image_size = image_size
        self.feature_maps = [[ceil(self.image_size[0]/step), ceil(self.image_size[1]/step)] for step in self.steps]
    def forward(self):
        anchors = []
        for k, f in enumerate(self.feature_maps):
            min_sizes = self.min_sizes[k]
            for i, j in product(range(f[0]), range(f[1])):
                for min_size in min_sizes:
                    s_kx = min_size / self.image_size[1]
                    s_ky = min_size / self.image_size[0]
                    dense_cx = [x * self.steps[k] / self.image_size[1] for x in [j + 0.5]]
                    dense_cy = [y * self.steps[k] / self.image_size[0] for y in [i + 0.5]]
                    for cy, cx in product(dense_cy, dense_cx):
                        anchors += [cx, cy, s_kx, s_ky]
        output = torch.Tensor(anchors).view(-1, 4)
        if self.clip: output.clamp_(max=1, min=0)
        return output

# ==========================================
# 2. MODELS
# ==========================================
def conv_bn(inp, oup, stride = 1, leaky = 0):
    return nn.Sequential(nn.Conv2d(inp, oup, 3, stride, 1, bias=False), nn.BatchNorm2d(oup), nn.LeakyReLU(negative_slope=leaky, inplace=True))
def conv_bn_no_relu(inp, oup, stride):
    return nn.Sequential(nn.Conv2d(inp, oup, 3, stride, 1, bias=False), nn.BatchNorm2d(oup))
def conv_bn1X1(inp, oup, stride, leaky=0):
    return nn.Sequential(nn.Conv2d(inp, oup, 1, stride, padding=0, bias=False), nn.BatchNorm2d(oup), nn.LeakyReLU(negative_slope=leaky, inplace=True))
def conv_dw(inp, oup, stride, leaky=0.1):
    return nn.Sequential(nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False), nn.BatchNorm2d(inp), nn.LeakyReLU(negative_slope=leaky, inplace=True), nn.Conv2d(inp, oup, 1, 1, 0, bias=False), nn.BatchNorm2d(oup), nn.LeakyReLU(negative_slope=leaky, inplace=True))

class SSH(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(SSH, self).__init__()
        assert out_channel % 4 == 0
        leaky = 0
        if (out_channel <= 64): leaky = 0.1
        self.conv3X3 = conv_bn_no_relu(in_channel, out_channel//2, stride=1)
        self.conv5X5_1 = conv_bn(in_channel, out_channel//4, stride=1, leaky = leaky)
        self.conv5X5_2 = conv_bn_no_relu(out_channel//4, out_channel//4, stride=1)
        self.conv7X7_2 = conv_bn(out_channel//4, out_channel//4, stride=1, leaky = leaky)
        self.conv7x7_3 = conv_bn_no_relu(out_channel//4, out_channel//4, stride=1)
    def forward(self, input):
        conv3X3 = self.conv3X3(input)
        conv5X5_1 = self.conv5X5_1(input); conv5X5 = self.conv5X5_2(conv5X5_1)
        conv7X7_2 = self.conv7X7_2(conv5X5_1); conv7X7 = self.conv7x7_3(conv7X7_2)
        out = torch.cat([conv3X3, conv5X5, conv7X7], dim=1)
        out = F.relu(out)
        return out

class FPN(nn.Module):
    def __init__(self, in_channels_list, out_channels):
        super(FPN, self).__init__()
        leaky = 0
        if (out_channels <= 64): leaky = 0.1
        self.output1 = conv_bn1X1(in_channels_list[0], out_channels, stride=1, leaky=leaky)
        self.output2 = conv_bn1X1(in_channels_list[1], out_channels, stride=1, leaky=leaky)
        self.output3 = conv_bn1X1(in_channels_list[2], out_channels, stride=1, leaky=leaky)
        self.merge1 = conv_bn(out_channels, out_channels, leaky=leaky)
        self.merge2 = conv_bn(out_channels, out_channels, leaky=leaky)
    def forward(self, input):
        input = list(input.values())
        output1 = self.output1(input[0]); output2 = self.output2(input[1]); output3 = self.output3(input[2])
        up3 = F.interpolate(output3, size=[output2.size(2), output2.size(3)], mode="nearest")
        output2 = output2 + up3; output2 = self.merge2(output2)
        up2 = F.interpolate(output2, size=[output1.size(2), output1.size(3)], mode="nearest")
        output1 = output1 + up2; output1 = self.merge1(output1)
        return [output1, output2, output3]

class MobileNetV1(nn.Module):
    def __init__(self):
        super(MobileNetV1, self).__init__()
        self.stage1 = nn.Sequential(conv_bn(3, 8, 2, leaky = 0.1), conv_dw(8, 16, 1), conv_dw(16, 32, 2), conv_dw(32, 32, 1), conv_dw(32, 64, 2), conv_dw(64, 64, 1))
        self.stage2 = nn.Sequential(conv_dw(64, 128, 2), conv_dw(128, 128, 1), conv_dw(128, 128, 1), conv_dw(128, 128, 1), conv_dw(128, 128, 1), conv_dw(128, 128, 1))
        self.stage3 = nn.Sequential(conv_dw(128, 256, 2), conv_dw(256, 256, 1))
    def forward(self, x):
        x = self.stage1(x); x = self.stage2(x); x = self.stage3(x)
        return x

class ClassHead(nn.Module):
    def __init__(self, inchannels=64, num_anchors=2):
        super(ClassHead, self).__init__()
        self.conv1x1 = nn.Conv2d(inchannels, num_anchors * 2, kernel_size=(1, 1), stride=1, padding=0)
    def forward(self, x):
        out = self.conv1x1(x); out = out.permute(0, 2, 3, 1).contiguous()
        return out.view(out.shape[0], -1, 2)

class BboxHead(nn.Module):
    def __init__(self, inchannels=64, num_anchors=2):
        super(BboxHead, self).__init__()
        self.conv1x1 = nn.Conv2d(inchannels, num_anchors * 4, kernel_size=(1, 1), stride=1, padding=0)
    def forward(self, x):
        out = self.conv1x1(x); out = out.permute(0, 2, 3, 1).contiguous()
        return out.view(out.shape[0], -1, 4)

class LandmarkHead(nn.Module):
    def __init__(self, inchannels=64, num_anchors=2):
        super(LandmarkHead, self).__init__()
        self.conv1x1 = nn.Conv2d(inchannels, num_anchors * 10, kernel_size=(1, 1), stride=1, padding=0)
    def forward(self, x):
        out = self.conv1x1(x); out = out.permute(0, 2, 3, 1).contiguous()
        return out.view(out.shape[0], -1, 10)

class RetinaFace(nn.Module):
    def __init__(self, cfg=None, phase='train'):
        super(RetinaFace, self).__init__()
        self.phase = phase
        backbone = MobileNetV1()
        self.body = _utils.IntermediateLayerGetter(backbone, cfg['return_layers'])
        in_channels_list = [32 * 2, 32 * 4, 32 * 8]
        out_channels = cfg['out_channel']
        self.fpn = FPN(in_channels_list, out_channels)
        self.ssh1 = SSH(out_channels, out_channels); self.ssh2 = SSH(out_channels, out_channels); self.ssh3 = SSH(out_channels, out_channels)
        self.ClassHead = self._make_head(ClassHead, cfg['out_channel'])
        self.BboxHead = self._make_head(BboxHead, cfg['out_channel'])
        self.LandmarkHead = self._make_head(LandmarkHead, cfg['out_channel'])

    def _make_head(self, head_cls, inchannels):
        return nn.ModuleList([head_cls(inchannels, 2) for _ in range(3)])

    def forward(self,inputs):
        out = self.body(inputs)
        fpn = self.fpn(out)
        features = [self.ssh1(fpn[0]), self.ssh2(fpn[1]), self.ssh3(fpn[2])]
        bbox_regressions = torch.cat([self.BboxHead[i](f) for i, f in enumerate(features)], dim=1)
        classifications = torch.cat([self.ClassHead[i](f) for i, f in enumerate(features)], dim=1)
        ldm_regressions = torch.cat([self.LandmarkHead[i](f) for i, f in enumerate(features)], dim=1)
        if self.phase == 'train': return (bbox_regressions, classifications, ldm_regressions)
        else: return (bbox_regressions, F.softmax(classifications, dim=-1), ldm_regressions)


class ArcFaceModel(nn.Module):
    def __init__(self, backbone='resnet50', embedding_size=512, num_classes=10572, pretrained=False):
        super(ArcFaceModel, self).__init__()
        
        # 1. Backbone
        if backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        
        # 2. Embedding Head
        self.embedding = nn.Sequential(
            nn.BatchNorm1d(in_features),      # Index 0
            nn.Dropout(0.4),                  # Index 1 <--- YOU MUST KEEP THIS!
            nn.Linear(in_features, embedding_size), # Index 2 (Matches checkpoint)
            nn.BatchNorm1d(embedding_size),   # Index 3
        )
        
        # 3. ArcFace Head
        self.arcface = nn.Identity() # For inference, we don't need the head
    
    def forward(self, x, labels=None):
        features = self.backbone(x)
        embeddings = self.embedding(features)
        return embeddings

# --- Face System ---
class FaceSystem:
    def __init__(self, retina_path, arcface_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Initializing Face System on {self.device}...")

        # 1. RetinaFace
        self.cfg = Config.RETINA_CFG
        self.detector = RetinaFace(cfg=self.cfg, phase='test').to(self.device)
        self.detector.eval()
        self._load_weights(self.detector, retina_path)

        # 2. ArcFace
        self.recognizer = ArcFaceModel(backbone='resnet50', embedding_size=512, num_classes=105).to(self.device)
        self.recognizer.eval()
        self._load_weights(self.recognizer, arcface_path)

        # 3. Transform
        self.val_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        print("✅ System Ready!")

    def _load_weights(self, model, path):
            try:
                print(f"📂 Loading weights from: {path}")
                checkpoint = torch.load(path, map_location=self.device)
                if 'model_state_dict' in checkpoint: 
                    checkpoint = checkpoint['model_state_dict']
            
                # Clean up 'module.' prefix
                state_dict = {k.replace('module.', ''): v for k, v in checkpoint.items()}
            
                # --- THE FIX ---
                # Remove the 'arcface.weight' (classification head) from the loaded data.
                # We don't need it for inference, and it causes shape mismatch errors 
                # if the number of classes changes (e.g., 105 vs 111).
                keys_to_remove = [k for k in state_dict.keys() if 'arcface' in k]
                for k in keys_to_remove:
                    del state_dict[k]
                    print(f"   Shape mismatch avoidance: Ignored {k}")

                # Load the rest (Backbone)
                model.load_state_dict(state_dict, strict=False)
                print("✅ Weights loaded successfully (Backbone only).")
            
            except Exception as e:
                print(f"⚠️ CRITICAL ERROR loading {path}: {e}")


    # Add this reference matrix at the top of your class or file
    # These are the standard reference points for a 112x112 ArcFace input
    REFERENCE_PTS = np.array([
        [38.2946, 51.6963], # Left Eye
        [73.5318, 51.5014], # Right Eye
        [56.0252, 71.7366], # Nose
        [41.5493, 92.3655], # Left Mouth Corner
        [70.7299, 92.2041]  # Right Mouth Corner
    ], dtype=np.float32)

    def align_face(self, img_raw, landmarks=None, box=None):
        """
        STANDARD ARCFACE ALIGNMENT (Affine Transform)
        """
        # If no landmarks, fall back to simple resize (will likely fail recognition)
        if landmarks is None or len(landmarks) == 0:
            return cv2.resize(img_raw, (112, 112))

        # 1. Reshape landmarks to 5x2
        try:
            landmarks = landmarks.reshape(5, 2).astype(np.float32)
        except:
            return cv2.resize(img_raw, (112, 112))

        # 2. Calculate the Affine Matrix (Similarity Transform)
        # We find the matrix that best maps the *current* landmarks to the *reference* points
        # estimateAffinePartial2D handles rotation, scale, and translation
        M, _ = cv2.estimateAffinePartial2D(landmarks, self.REFERENCE_PTS)

        # 3. Warping
        # This rotates and scales the image so the eyes match the reference
        aligned_face = cv2.warpAffine(img_raw, M, (112, 112), borderValue=0.0)

        return aligned_face

    def detect_face(self, img_bgr, conf_thresh=0.6, nms_thresh=0.4):
        img = np.float32(img_bgr)
        im_height, im_width, _ = img.shape
        scale = torch.Tensor([img.shape[1], img.shape[0], img.shape[1], img.shape[0]]).to(self.device)
        img -= (104, 117, 123); img = img.transpose(2, 0, 1)
        img = torch.from_numpy(img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            loc, conf, landms = self.detector(img)
        
        priorbox = PriorBox(self.cfg, image_size=(im_height, im_width))
        priors = priorbox.forward().to(self.device)
        boxes = decode(loc.data.squeeze(0), priors.data, self.cfg['variance'])
        boxes = boxes * scale / 1; boxes = boxes.cpu().numpy()
        scores = conf.squeeze(0).data.cpu().numpy()[:, 1]
        landms = decode_landm(landms.data.squeeze(0), priors.data, self.cfg['variance'])
        scale1 = torch.Tensor([img_bgr.shape[1], img_bgr.shape[0]] * 5).to(self.device)
        landms = landms * scale1 / 1; landms = landms.cpu().numpy()

        inds = np.where(scores > conf_thresh)[0]
        boxes = boxes[inds]; landms = landms[inds]; scores = scores[inds]
        order = scores.argsort()[::-1]
        boxes = boxes[order]; landms = landms[order]; scores = scores[order]
        
        dets = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32, copy=False)
        keep = py_cpu_nms(dets, nms_thresh)
        return dets[keep, :], landms[keep]

    def predict_embedding_from_aligned(self, aligned_face):
        # Expects 112x112 BGR Crop
        aligned_face_rgb = cv2.cvtColor(aligned_face, cv2.COLOR_BGR2RGB)
        tensor_img = self.val_transform(aligned_face_rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            embedding = self.recognizer(tensor_img)
            embedding = F.normalize(embedding).cpu().numpy()[0]
        return embedding