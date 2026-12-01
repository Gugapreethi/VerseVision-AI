import streamlit as st
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from groq import Groq
import torch

st.set_page_config(
    page_title="VerseVision AI",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 VerseVision AI")
st.subheader("Image-to-Caption and Classical Tamil Poetry Generator")
st.write(
    "Transform your photographs into meaningful captions, "
    "classical Tamil poetry and poetic English translations."
)

# Load BLIP model
@st.cache_resource
def load_blip():
    processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    return processor, model

# Image input
st.markdown("### Capture or Upload an Image")

tab1, tab2 = st.tabs(["📷 Camera", "📁 Upload Image"])

with tab1:
    camera_image = st.camera_input("Take a photograph")

with tab2:
    uploaded_image = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

image_file = camera_image if camera_image is not None else uploaded_image

if image_file is not None:
    image = Image.open(image_file).convert("RGB")

    st.image(
        image,
        caption="Your selected photograph",
        use_container_width=True
    )

    if st.button("✨ Generate Tamil Poetry", type="primary"):

        with st.spinner("Analyzing the image with Deep Learning..."):
            processor, model = load_blip()

            inputs = processor(
                image,
                return_tensors="pt"
            )

            with torch.no_grad():
                output = model.generate(**inputs)

            caption = processor.decode(
                output[0],
                skip_special_tokens=True
            )

        st.success("Image caption generated!")
        st.markdown("### 🖼️ AI Image Caption")
        st.write(caption)

        api_key = st.secrets.get("GROQ_API_KEY", "")

        if not api_key:
            st.error(
                "Groq API key is missing. "
                "Please configure GROQ_API_KEY in Streamlit Secrets."
            )
            st.stop()

        with st.spinner("Creating classical Tamil poetry..."):

            client = Groq(api_key=api_key)

            prompt = f"""
            You are a Tamil literary poet.

            Based on this image caption: "{caption}"

            Generate the following:

            1. A beautiful classical-style Tamil poem in Tamil.
            2. An accurate and poetic English translation.
            3. A short explanation of the emotions and imagery.

            The Tamil poem must be written in Tamil script.
            Do not generate transliteration.
            Make the poem original, expressive and meaningful.
            """

            response = client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7
            )

            poem_result = response.choices[0].message.content

        st.markdown("---")
        st.markdown("## 🌸 Generated Poetry")

        st.markdown("### தமிழ் கவிதை")
        st.write(poem_result)

        st.markdown("---")
        st.caption(
            "VerseVision AI | Deep Learning + Generative AI"
        )