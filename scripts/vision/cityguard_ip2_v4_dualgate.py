import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image


class CityGuardDualGatePredictor:
    CLASSES = [
        "Pothole",
        "Spam_Irrelevant",
        "Streetlight_Fault",
        "Urban_Trash",
        "Water_Leakage",
    ]
    SPAM_IDX = 1

    MESSAGES = {
        "AUTO_ACCEPTED": {
            "tr": "Bildiriminiz otomatik olarak doğrulandı ve mekansal kümeleme sistemine aktarıldı.",
            "ar": "تم التحقق من البلاغ تلقائياً وإرساله لنظام التجميع المكاني.",
        },
        "REJECT_SPAM": {
            "tr": "Yüklenen görüntüde belediye müdahalesi gerektiren bir altyapı arızası tespit edilemedi.",
            "ar": "لم يتم رصد عطل بنية تحتية يستدعي تدخل البلدية في الصورة المرفقة.",
        },
        "NEEDS_REVIEW": {
            "tr": "Görüntüde belirsizlik veya parazit tespit edildi; lütfen arızayı daha net ve yakından yeniden fotoğraflayın.",
            "ar": "يوجد التباس أو تداخل في الصورة؛ يرجى إعادة تصوير العطل بزاوية أوضح وأقرب.",
        },
    }

    def __init__(
        self,
        v3_weights_path: str,
        v4_weights_path: str,
        device: str = None,
        v3_spam_retake: float = 0.15,
        v4_spam_veto: float = 0.72,
        v3_override_conf: float = 0.96,
        accept_conf: float = 0.75,
        max_top2_competitor: float = 0.15,
    ):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.v3_spam_retake = v3_spam_retake
        self.v4_spam_veto = v4_spam_veto
        self.v3_override_conf = v3_override_conf
        self.accept_conf = accept_conf
        self.max_top2_competitor = max_top2_competitor

        self.model_v3 = self._load_resnet50(v3_weights_path)
        self.model_v4 = self._load_resnet50(v4_weights_path)

        self.norm_tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def _load_resnet50(self, weights_path: str) -> nn.Module:
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(self.CLASSES))
        ckpt = torch.load(weights_path, map_location=self.device)
        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state)
        return model.to(self.device).eval()

    def _build_4_views(self, img: Image.Image) -> torch.Tensor:
        w, h = img.size
        crop_w, crop_h = int(w * 0.85), int(h * 0.85)
        left, top = (w - crop_w) // 2, (h - crop_h) // 2

        v1 = img
        v2 = img.transpose(Image.FLIP_LEFT_RIGHT)
        v3 = img.crop((left, top, left + crop_w, top + crop_h))
        v4 = v3.transpose(Image.FLIP_LEFT_RIGHT)

        views = [self.norm_tf(v) for v in (v1, v2, v3, v4)]
        return torch.stack(views, dim=0).to(self.device)

    @torch.no_grad()
    def predict(self, image_input) -> dict:
        img = (
            Image.open(image_input).convert("RGB")
            if isinstance(image_input, str)
            else image_input.convert("RGB")
        )
        batch = self._build_4_views(img)

        probs_v3 = F.softmax(self.model_v3(batch), dim=1)
        probs_v4 = F.softmax(self.model_v4(batch), dim=1)

        mean_v3 = probs_v3.mean(dim=0)
        mean_v4 = probs_v4.mean(dim=0)

        sorted_probs, sorted_indices = torch.sort(mean_v3, descending=True)
        v3_top_conf = float(sorted_probs[0].item())
        v3_top_idx = int(sorted_indices[0].item())
        v3_top_cls = self.CLASSES[v3_top_idx]

        v3_top2_conf = float(sorted_probs[1].item())
        v3_top2_cls = self.CLASSES[int(sorted_indices[1].item())]

        v4_spam_prob = float(mean_v4[self.SPAM_IDX].item())
        v3_spam_prob = float(mean_v3[self.SPAM_IDX].item())

        view_preds_v3 = torch.argmax(probs_v3, dim=1)
        votes = int((view_preds_v3 == v3_top_idx).sum().item())

        # 1. الرفض النهائي (REJECT_SPAM): فقط إذا فاز Spam كـ Top-1 في v3 أو تدخّل فيتو v4
        # فيتو v4 يشتغل إذا كانت ثقة v4 >= 72% (ما لم يكن v3 واثقاً 99.6%+ و v4 غير متأكد)
        veto_triggered = (
            v4_spam_prob >= 0.85
            or (v4_spam_prob >= self.v4_spam_veto and v3_top_conf < 0.995)
        )
        if v3_top_cls == "Spam_Irrelevant" or veto_triggered:
            action = "REJECT_SPAM"
            final_class = "Spam_Irrelevant"
            reason = (
                f"v4 Hard-Negative Veto ({v4_spam_prob*100:.1f}%)"
                if veto_triggered
                else f"v3 Top-1 Spam ({v3_spam_prob*100:.1f}%)"
            )
            route_to_clustering = False

        # 2. طلب إعادة التصوير / المراجعة (NEEDS_REVIEW): إذا كان Spam >= 15% أو Top-2 >= 15%
        elif v3_spam_prob >= self.v3_spam_retake:
            action = "NEEDS_REVIEW"
            final_class = v3_top_cls
            reason = f"Retake Requested: Spam Risk ({v3_spam_prob*100:.1f}% >= 15%)"
            route_to_clustering = False

        elif v3_top2_conf >= self.max_top2_competitor:
            action = "NEEDS_REVIEW"
            final_class = v3_top_cls
            reason = f"Retake Requested: Top-2 ({v3_top2_cls} {v3_top2_conf*100:.1f}% >= 15%)"
            route_to_clustering = False

        # 3. القبول التلقائي الصارم (AUTO_ACCEPTED)
        elif votes == 4 and v3_top_conf >= self.accept_conf:
            action = "AUTO_ACCEPTED"
            final_class = v3_top_cls
            reason = f"4/4 Unanimous & Clean (Top-2: {v3_top2_conf*100:.1f}%)"
            route_to_clustering = True

        # 4. عدم إجماع الزوايا الأربع
        else:
            action = "NEEDS_REVIEW"
            final_class = v3_top_cls
            reason = f"Retake Requested: View Disagreement ({votes}/4)"
            route_to_clustering = False

        all_probs_pct = {
            self.CLASSES[i]: round(float(mean_v3[i].item()) * 100, 2)
            for i in range(len(self.CLASSES))
        }

        return {
            "final_class": final_class,
            "confidence": round(v3_top_conf * 100, 2),
            "v4_spam_score": round(v4_spam_prob * 100, 2),
            "action": action,
            "consensus": f"{votes}/4",
            "reason": reason,
            "route_to_clustering": route_to_clustering,
            "user_message_tr": self.MESSAGES[action]["tr"],
            "user_message_ar": self.MESSAGES[action]["ar"],
            "all_probs": all_probs_pct,
        }
