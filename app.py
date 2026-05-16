import os
import tempfile
import streamlit as st

# Import the optimized logic from the unified engine
from unified_multimodal_engine import get_multimodal_skin_advice

st.set_page_config(page_title="Skin AI Assistant", page_icon="🧴", layout="centered")
st.title("Skin AI Assistant")
st.write("Upload a skin image and describe your symptoms for a detailed analysis.")

uploaded_image = st.file_uploader(
    "Upload image (required for this engine)",
    type=["png", "jpg", "jpeg", "webp"],
)
user_text = st.text_area(
    "Describe your symptoms (e.g., duration, itchiness, location)",
    height=120,
    placeholder="Example: Red itchy patches on cheeks for 2 weeks",
)

if st.button("Get Advice", type="primary"):
    # The unified engine specifically requires an image to start analysis
    if uploaded_image is None:
        st.error("Please upload an image for analysis.")
    else:
        with st.spinner("Analyzing image and consulting clinical guidelines..."):
            
            # 1. Save uploaded image to a temporary file
            suffix = os.path.splitext(uploaded_image.name)[1] or ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_image.getbuffer())
                temp_image_path = tmp.name
            
            try:
                # 2. Call the optimized unified engine
                response_text = get_multimodal_skin_advice(temp_image_path, user_text)

                # 3. Show the Results
                st.subheader("Dermatology AI Analysis")
                st.markdown(response_text)
            
            except Exception as e:
                st.error(f"An error occurred: {e}")
            
            finally:
                # 4. Clean up the temporary file
                if os.path.exists(temp_image_path):
                    os.remove(temp_image_path)

        # Display the uploaded image
        st.image(uploaded_image, caption="Uploaded Image", use_container_width=True)

st.caption("Educational support only. This AI is not a doctor. For diagnosis/treatment, always consult a dermatologist.")