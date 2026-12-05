from pathlib import Path

import joblib
import streamlit as st

from prepare import light, strong, without_source

MODEL_PATH = Path(__file__).resolve().parent / "outputs" / "rf.joblib"
STYLE_PATH = Path(__file__).with_name("demo.css")
SAMPLE = (
    "The city council approved a proposal to extend evening bus service on three routes. "
    "The change will begin in September and run for six months. Transit officials said "
    "they would review ridership and publish the results before deciding whether to keep the schedule."
)


@st.cache_resource
def load_model(path, modified_at):
    return joblib.load(path)


def use_sample():
    st.session_state["article_text"] = SAMPLE
    st.session_state["submission"] = SAMPLE


def clear_article():
    st.session_state["article_text"] = ""
    st.session_state.pop("submission", None)


st.set_page_config(page_title="Bàn đọc tin", page_icon="🗞️", layout="wide")
st.html(f"<style>{STYLE_PATH.read_text(encoding='utf-8')}</style>")
st.html("""
<header class="news-hero">
    <div class="news-strip">Demo phân loại bài báo tiếng Anh</div>
    <div class="news-intro">
        <div>
            <h1>Bàn đọc <em>tin.</em></h1>
            <p>Dán một bài báo hoặc thử mẫu có sẵn để xem Random Forest phân loại.</p>
        </div>
        <div class="news-art" aria-hidden="true">
            <div class="news-disc"></div>
            <div class="news-paper">
                <div class="news-masthead">PRESS</div>
                <div class="news-block"></div>
                <i></i><i></i><i></i>
            </div>
            <div class="news-mark">↗</div>
        </div>
    </div>
</header>
""")

editor, result = st.columns([1.55, 1], gap="medium", vertical_alignment="top")
with editor:
    with st.container(key="news_editor"):
        st.subheader("Nội dung bài báo")
        sample, clear, _ = st.columns([1, 1, 2])
        with sample:
            st.button("Thử bài mẫu", on_click=use_sample)
        with clear:
            st.button("Xóa nội dung", on_click=clear_article)
        article = st.text_area(
            "Nội dung bài báo tiếng Anh", height=205, max_chars=30_000,
            placeholder="Dán nội dung bài báo tiếng Anh tại đây…",
            key="article_text", label_visibility="collapsed",
        )
        if st.button("Phân tích bài báo", type="primary"):
            st.session_state["submission"] = article
        if article == SAMPLE:
            st.caption("Mẫu minh họa được viết cho demo.")

with result, st.container(key="news_result"):
    st.subheader("Kết quả phân loại")
    if st.session_state.get("submission") != article:
        st.write("Kết quả sẽ hiển thị tại đây sau khi bạn phân tích bài báo.")
    else:
        cleaned = strong(without_source(light(article)))
        if not cleaned:
            st.warning("Hãy nhập nội dung bài báo tiếng Anh.")
        elif not MODEL_PATH.is_file():
            st.error("Thiếu outputs/rf.joblib. Chạy prepare.py rồi train.py để tạo mô hình.")
        else:
            model = load_model(MODEL_PATH, MODEL_PATH.stat().st_mtime_ns)
            if model.named_steps["tfidf"].transform([cleaned]).nnz == 0:
                st.warning("Văn bản không có từ hoặc cụm từ trong từ vựng của mô hình.")
            else:
                real, fake = model.predict_proba([cleaned])[0]
                prediction = "Tin giả" if fake > real else "Tin thật"
                st.markdown(f"### {prediction}")
                st.progress(float(real), text=f"Điểm lớp tin thật · {real:.1%}")
                st.progress(float(fake), text=f"Điểm lớp tin giả · {fake:.1%}")
    st.caption("Điểm mô hình phản ánh mẫu đã học từ dữ liệu Kaggle. Hãy đối chiếu nguồn và bằng chứng khi kiểm chứng tin.")
