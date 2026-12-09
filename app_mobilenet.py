"""NEU-DET Çelik Yüzey Kusuru Sınıflandırma — MobileNetV2 Streamlit Arayüzü."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from mobilenet_model_utils import (
    DEFAULT_CHECKPOINT_PATH,
    PROJECT_ROOT,
    format_class_name,
    load_trained_model,
    predict_image,
    resolve_device,
)

TEST_DIR = PROJECT_ROOT / "data" / "splits" / "test"
OUTPUTS_DIR = PROJECT_ROOT / "outputs_mobilenet"
REPORT_PATH = OUTPUTS_DIR / "evaluation_report.json"
PREDS_CSV_PATH = OUTPUTS_DIR / "test_predictions.csv"
RESNET_REPORT_PATH = PROJECT_ROOT / "outputs" / "evaluation_report.json"

st.set_page_config(
    page_title="MobileNetV2 Yüzey Kusuru Sınıflandırma",
    page_icon="📱",
    layout="wide",
)


@st.cache_resource
def get_model_bundle():
    device = resolve_device()
    model, class_names, metadata = load_trained_model(DEFAULT_CHECKPOINT_PATH, device=device)
    return model, class_names, metadata, device


def main() -> None:
    st.title("MobileNetV2 Transfer Learning — Çelik Yüzey Kusuru Sınıflandırma")
    st.caption(
        "NEU-DET veri seti üzerinde eğitilmiş MobileNetV2 modeli ile daha önce görülmemiş görüntülerde canlı tahmin ve hata analizi."
    )

    if not DEFAULT_CHECKPOINT_PATH.exists():
        st.error(
            "Model dosyası (`models/mobilenet_v2_best.pth`) henüz oluşturulmamış. "
            "Önce `python train_mobilenet.py` çalıştırın."
        )
        return

    model, class_names, metadata, device = get_model_bundle()

    with st.sidebar:
        st.header("Model Özeti")
        st.write(f"**Mimari:** {metadata.get('architecture', 'mobilenet_v2').upper()}")
        st.write(f"**Cihaz:** {device.type.upper()}")
        val_acc = metadata.get("val_acc")
        if val_acc is not None:
            st.write(f"**En İyi Val Doğruluğu:** %{val_acc * 100:.2f} (Epoch {metadata.get('epoch')})")
        if REPORT_PATH.exists():
            with REPORT_PATH.open("r", encoding="utf-8") as f:
                rep = json.load(f)
            st.write(f"**Test Doğruluğu:** %{rep['test_accuracy'] * 100:.2f}")
            st.write(f"**Test Doğru / Yanlış:** {rep['test_correct']} / {rep['test_wrong']}")
        st.markdown("---")
        st.write("**Sınıflar (6 adet):**")
        for cls in class_names:
            st.write(f"- {format_class_name(cls)}")

    tab_predict, tab_examples, tab_metrics = st.tabs(
        [
            "Yeni Görüntü Tahmini",
            "Doğru & Yanlış Tahmin Örnekleri",
            "Model Performansı",
        ]
    )

    with tab_predict:
        st.subheader("Modelin Daha Önce Görmediği Bir Görüntü Üzerinde Tahmin")
        col_left, col_right = st.columns([1, 1.2])

        all_test_images = sorted(TEST_DIR.rglob("*.jpg")) if TEST_DIR.exists() else []
        selected_image: Image.Image | None = None
        selected_caption = ""
        true_label_known: str | None = None

        with col_left:
            uploaded = st.file_uploader("Kendi görselinizi yükleyin (.jpg, .png)", type=["jpg", "jpeg", "png"])
            if uploaded is not None:
                selected_image = Image.open(uploaded).convert("RGB")
                selected_caption = f"Yüklenen dosya: {uploaded.name}"
            elif all_test_images:
                if "mobilenet_random_test_idx" not in st.session_state:
                    st.session_state["mobilenet_random_test_idx"] = 0
                if st.button("Rastgele Test Görseli Seç (Unseen)", type="primary"):
                    st.session_state["mobilenet_random_test_idx"] = random.randint(0, len(all_test_images) - 1)
                chosen_path = all_test_images[st.session_state["mobilenet_random_test_idx"]]
                selected_image = Image.open(chosen_path).convert("RGB")
                true_label_known = chosen_path.parent.name
                selected_caption = f"Test görseli: {chosen_path.name}"

            if selected_image is not None:
                st.image(selected_image, caption=selected_caption, width=320)

        with col_right:
            if selected_image is not None:
                preds = predict_image(model, selected_image, class_names, device=device, top_k=len(class_names))
                top1 = preds[0]
                if true_label_known is not None:
                    is_ok = top1["class_name"] == true_label_known
                    if is_ok:
                        st.success(
                            f"DOĞRU TAHMİN | Gerçek: {format_class_name(true_label_known)} | "
                            f"Tahmin: {top1['display_name']} (%{top1['probability']*100:.2f})"
                        )
                    else:
                        st.error(
                            f"YANLIŞ TAHMİN | Gerçek: {format_class_name(true_label_known)} | "
                            f"Tahmin: {top1['display_name']} (%{top1['probability']*100:.2f})"
                        )
                else:
                    st.info(
                        f"Tahmin: **{top1['display_name']}** (Güven: **%{top1['probability']*100:.2f}**)"
                    )

                prob_df = pd.DataFrame(
                    [
                        {
                            "Sınıf": p["display_name"],
                            "Olasılık (%)": round(p["probability"] * 100, 2),
                        }
                        for p in preds
                    ]
                )
                st.bar_chart(prob_df.set_index("Sınıf"))
                st.dataframe(prob_df, hide_index=True, use_container_width=True)

    with tab_examples:
        st.subheader("Görmediği Test Kümesinden Doğru ve Yanlış Tahminler")
        summary_img = OUTPUTS_DIR / "sample_predictions_summary.png"
        if summary_img.exists():
            st.image(str(summary_img), caption="5 Doğru ve Yanlış Tahmin Özeti", use_container_width=True)

        if PREDS_CSV_PATH.exists():
            df = pd.read_csv(PREDS_CSV_PATH)
            c1, c2 = st.columns(2)
            with c1:
                status_filter = st.selectbox("Tahmin Durumu", ["Tümü", "Sadece Doğru", "Sadece Yanlış"])
            with c2:
                cls_filter = st.selectbox("Gerçek Sınıf", ["Tümü"] + class_names)

            filtered = df.copy()
            if status_filter == "Sadece Doğru":
                filtered = filtered[filtered["correct"] == True]  # noqa: E712
            elif status_filter == "Sadece Yanlış":
                filtered = filtered[filtered["correct"] == False]  # noqa: E712

            if cls_filter != "Tümü":
                filtered = filtered[filtered["true_label"] == cls_filter]

            st.write(f"Gösterilen örnek sayısı: **{len(filtered)}** (maksimum 12 görsel önizlemesi)")
            preview = filtered.head(12)
            cols = st.columns(3)
            for idx, (_, row) in enumerate(preview.iterrows()):
                with cols[idx % 3]:
                    img_p = Path(row["path"])
                    if img_p.exists():
                        st.image(str(img_p), use_container_width=True)
                    badge = "✅ DOĞRU" if row["correct"] else "❌ YANLIŞ"
                    st.markdown(
                        f"**{badge}** `{row['filename']}`  \n"
                        f"Gerçek: `{row['true_label']}`  \n"
                        f"Tahmin: `{row['pred_label']}` (%{row['confidence']*100:.1f})"
                    )
        else:
            st.info("Test tahmin tablosu için önce `python evaluate_mobilenet.py` çalıştırın.")

    with tab_metrics:
        st.subheader("Eğitim Eğrileri ve Test Performans Metrikleri")
        col_a, col_b = st.columns(2)
        curves_img = OUTPUTS_DIR / "training_curves.png"
        cm_img = OUTPUTS_DIR / "confusion_matrix.png"
        with col_a:
            if curves_img.exists():
                st.image(str(curves_img), caption="Eğitim & Doğrulama Kayıp/Doğruluk Eğrileri", use_container_width=True)
        with col_b:
            if cm_img.exists():
                st.image(str(cm_img), caption="Test Kümesi Karışıklık Matrisi", use_container_width=True)

        if REPORT_PATH.exists():
            with REPORT_PATH.open("r", encoding="utf-8") as f:
                report = json.load(f)
            cls_rep = report["classification_report"]
            rows = []
            for cls in class_names:
                m = cls_rep[cls]
                rows.append(
                    {
                        "Sınıf": format_class_name(cls),
                        "Precision": round(m["precision"] * 100, 2),
                        "Recall": round(m["recall"] * 100, 2),
                        "F1-Score": round(m["f1-score"] * 100, 2),
                        "Destek (Adet)": int(m["support"]),
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

            if RESNET_REPORT_PATH.exists():
                with RESNET_REPORT_PATH.open("r", encoding="utf-8") as rf:
                    resnet_rep = json.load(rf)
                st.markdown("#### Model Karşılaştırması (MobileNetV2 vs ResNet-18)")
                cmp_df = pd.DataFrame(
                    [
                        {
                            "Model": "MobileNetV2",
                            "Test Doğruluğu (%)": round(report["test_accuracy"] * 100, 2),
                            "Macro F1 (%)": round(report["macro_f1"] * 100, 2),
                            "Doğru / Yanlış": f"{report['test_correct']} / {report['test_wrong']}",
                        },
                        {
                            "Model": "ResNet-18",
                            "Test Doğruluğu (%)": round(resnet_rep["test_accuracy"] * 100, 2),
                            "Macro F1 (%)": round(resnet_rep["macro_f1"] * 100, 2),
                            "Doğru / Yanlış": f"{resnet_rep['test_correct']} / {resnet_rep['test_wrong']}",
                        },
                    ]
                )
                st.dataframe(cmp_df, hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
