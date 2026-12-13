import os
import sys
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image, ImageOps


class CityGuardIP2Verifier:
    CLASS_NAMES = [
        "Pothole",
        "Spam_Irrelevant",
        "Streetlight_Fault",
        "Urban_Trash",
        "Water_Leakage",
    ]

    def __init__(
        self,
        model_path: str,
        auto_accept_threshold: float = 0.75,
        human_review_min_threshold: float = 0.60,
        spam_veto_threshold: float = 0.15,
        second_class_max_threshold: float = 0.15,
        device: str | None = None,
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model checkpoint not found at: {model_path}")

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.auto_accept_threshold = auto_accept_threshold
        self.human_review_min_threshold = human_review_min_threshold
        self.spam_veto_threshold = spam_veto_threshold
        self.second_class_max_threshold = second_class_max_threshold

        self.model = models.resnet50(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, len(self.CLASS_NAMES))
        checkpoint = torch.load(model_path, map_location=self.device)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        self.model.load_state_dict(state_dict)
        self.model = self.model.to(self.device)
        self.model.eval()

        self.base_tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    @staticmethod
    def _build_tta_views(img_pil: Image.Image) -> list[Image.Image]:
        w, h = img_pil.size
        v1 = img_pil
        v2 = ImageOps.mirror(img_pil)
        v3 = img_pil.crop((int(w * 0.075), int(h * 0.075), int(w * 0.925), int(h * 0.925)))
        v4 = img_pil.crop((int(w * 0.075), int(h * 0.15), int(w * 0.925), h))
        return [v1, v2, v3, v4]

    def verify_image(self, image_input: str | Image.Image, retry_count: int = 0) -> dict:
        if isinstance(image_input, str):
            img_pil = Image.open(image_input).convert("RGB")
        else:
            img_pil = image_input.convert("RGB")

        views = self._build_tta_views(img_pil)
        batch = torch.stack([self.base_tf(v) for v in views]).to(self.device)

        with torch.no_grad():
            logits = self.model(batch)
            view_probs = F.softmax(logits, dim=1)
            mean_probs = view_probs.mean(dim=0)
            view_preds = torch.argmax(view_probs, dim=1)

        sorted_probs, sorted_indices = torch.sort(mean_probs, descending=True)
        pred_class = self.CLASS_NAMES[sorted_indices[0].item()]
        confidence = round(sorted_probs[0].item(), 4)
        second_class = self.CLASS_NAMES[sorted_indices[1].item()]
        second_prob = round(sorted_probs[1].item(), 4)

        spam_prob = mean_probs[self.CLASS_NAMES.index("Spam_Irrelevant")].item()
        all_probs = {
            name: round(p.item() * 100, 2)
            for name, p in zip(self.CLASS_NAMES, mean_probs)
        }

        any_view_spam = any(
            self.CLASS_NAMES[idx.item()] == "Spam_Irrelevant" for idx in view_preds
        )
        if (
            pred_class == "Spam_Irrelevant"
            or any_view_spam
            or spam_prob >= self.spam_veto_threshold
        ):
            return {
                "action": "REJECT_SPAM",
                "route_to_clustering": False,
                "route_to_human_queue": False,
                "predicted_class": "Spam_Irrelevant",
                "confidence": round(spam_prob, 4),
                "consensus": f"{len(set(view_preds.tolist()))} classes across 4 views",
                "user_message_tr": "Görsel reddedildi: Geçerli bir altyapı arızası tespit edilemedi. Lütfen arızayı doğrudan ve net çekin.",
                "user_message_ar": "تم رفض الصورة: لم يتم رصد أي عطل بنية تحتية صالح. يرجى تصوير العطل بشكل مباشر وواضح.",
                "all_probs": all_probs,
            }

        unanimous = len(set(view_preds.tolist())) == 1
        if (
            unanimous
            and confidence >= self.auto_accept_threshold
            and second_prob < self.second_class_max_threshold
        ):
            return {
                "action": "AUTO_ACCEPTED",
                "route_to_clustering": True,
                "route_to_human_queue": False,
                "predicted_class": pred_class,
                "confidence": confidence,
                "consensus": "4/4 Unanimous & Clear Margin",
                "user_message_tr": "Bildiriminiz otomatik olarak doğrulandı ve mekansal kümeleme sistemine aktarıldı.",
                "user_message_ar": "تم التحقق من البلاغ تلقائياً وإرساله لنظام التجميع المكاني.",
                "all_probs": all_probs,
            }

        if retry_count == 0:
            return {
                "action": "PROMPT_RECAPTURE",
                "route_to_clustering": False,
                "route_to_human_queue": False,
                "predicted_class": pred_class,
                "confidence": confidence,
                "consensus": f"Ambiguous ({pred_class} {confidence*100:.1f}% vs {second_class} {second_prob*100:.1f}%)",
                "user_message_tr": "Görüntüde birden fazla unsur tespit edildi veya açı uzak. Lütfen arızaya yaklaşıp merkeze alarak tekrar çekin.",
                "user_message_ar": "تم رصد أكثر من عنصر في الصورة أو الزاوية بعيدة. يرجى الاقتراب من العطل ووضعه في منتصف الإطار وإعادة التصوير.",
                "all_probs": all_probs,
            }

        if confidence >= self.human_review_min_threshold:
            return {
                "action": "HUMAN_REVIEW",
                "route_to_clustering": False,
                "route_to_human_queue": True,
                "predicted_class": pred_class,
                "confidence": confidence,
                "consensus": "Escalated after recapture",
                "user_message_tr": "Görseliniz alındı ve otomatik olarak uzman inceleme ekibine yönlendirildi.",
                "user_message_ar": "تم استلام الصورة وتحويلها تلقائياً إلى فريق التحقق المختص.",
                "all_probs": all_probs,
            }

        return {
            "action": "REJECT_LOW_CONFIDENCE",
            "route_to_clustering": False,
            "route_to_human_queue": False,
            "predicted_class": pred_class,
            "confidence": confidence,
            "consensus": "Rejected after recapture",
            "user_message_tr": "Tekrar denemeye rağmen arıza doğrulanamadı. Bildirim iptal edildi.",
            "user_message_ar": "تعذّر التحقق من وجود عطل بعد إعادة المحاولة. تم إلغاء البلاغ.",
            "all_probs": all_probs,
        }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Usage: python cityguard_ip2_inference.py <image_path> [retry_count]"}))
        sys.exit(1)

    img_path = sys.argv[1]
    retries = int(sys.argv[2]) if len(sys.argv) >= 3 else 0
    weights_path = os.getenv("CITYGUARD_MODEL_PATH", "best_resnet50_ip2_v3.pth")

    verifier = CityGuardIP2Verifier(model_path=weights_path)
    result = verifier.verify_image(img_path, retry_count=retries)
    print(json.dumps(result, ensure_ascii=False))
