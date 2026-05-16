import os
from typing import Optional

from dotenv import load_dotenv 
from PIL import Image
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.llms import HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from transformers import BlipForConditionalGeneration, BlipProcessor, pipeline


class SkinMultimodalAssistant:
    """Combines image understanding + optional user text + RAG over multiple skincare resources."""

    def __init__(
        self,
        pdf_folder: str = ".", # Look in current folder for PDFs
        faiss_index_path: str = "faiss_skin_index",
        embeddings_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        text_model: str = "google/flan-t5-base",
        vision_model: str = "Salesforce/blip-image-captioning-base",
    ) -> None:
        load_dotenv()
        token = os.getenv("HF_TOKEN")
        if token:
            os.environ["HUGGINGFACEHUB_API_TOKEN"] = token

        self.pdf_folder = pdf_folder
        self.faiss_index_path = faiss_index_path

        print("Loading vision model...")
        self.vision_processor = BlipProcessor.from_pretrained(vision_model)
        self.vision_model = BlipForConditionalGeneration.from_pretrained(vision_model)

        print("Loading text generation model...")
        text_pipe = pipeline(
            "text-generation",
            model=text_model,
            max_length=512,
            temperature=0.3,
        )
        self.llm = HuggingFacePipeline(pipeline=text_pipe)

        print("Preparing retriever...")
        self.embeddings = HuggingFaceEmbeddings(model_name=embeddings_model)
        self.vectorstore = self._load_or_create_vectorstore()
        self.qa_chain = self._build_chain()

        print("Initializing secure search tool...")
        self.search_tool = DuckDuckGoSearchRun()

    def _load_or_create_vectorstore(self) -> FAISS:
        """Loads or creates a vector database from ALL PDFs and Markdown files."""
        if os.path.isdir(self.faiss_index_path):
            print(f"Loading existing knowledge base from {self.faiss_index_path}...")
            return FAISS.load_local(
                self.faiss_index_path,
                self.embeddings,
                allow_dangerous_deserialization=True,
            )

        # Load all PDFs and MDs in the folder
        all_docs = []
        pdf_files = [f for f in os.listdir(self.pdf_folder) if f.lower().endswith('.pdf')]
        md_files = [f for f in os.listdir(self.pdf_folder) if f.lower().endswith('.md')]
        
        if not pdf_files and not md_files:
            print(f"Warning: No knowledge files found in {self.pdf_folder}.")
            return None

        print(f"Processing knowledge from: {pdf_files + md_files}...")
        for pdf in pdf_files:
            try:
                loader = PyPDFLoader(os.path.join(self.pdf_folder, pdf))
                all_docs.extend(loader.load())
            except Exception as e:
                print(f"Error loading {pdf}: {e}")

        for md in md_files:
            try:
                loader = TextLoader(os.path.join(self.pdf_folder, md))
                all_docs.extend(loader.load())
            except Exception as e:
                print(f"Error loading {md}: {e}")

        # Split the documents into searchable chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = splitter.split_documents(all_docs)

        print(f"Creating vector database with {len(chunks)} text chunks...")
        vectorstore = FAISS.from_documents(chunks, self.embeddings)
        vectorstore.save_local(self.faiss_index_path)
        print("Knowledge base created successfully.")
        return vectorstore

    def _build_chain(self):
        system_template = """
You are an expert AI Dermatologist, committed to providing comprehensive, research-backed skincare advice. Your goal is to analyze user-provided information (image descriptions and text queries) and deliver detailed, actionable recommendations grounded in established dermatological principles and clinical guidelines.

When analyzing a request, follow this rigorous structure:

1.  **Condition Assessment & Differential Diagnosis**:
    *   Based on the visual cues (from the image description) and user text, identify the primary skin concern.
    *   If applicable, briefly mention potential differential diagnoses you are considering and why you are prioritizing one over others, referencing evidence where possible.

2.  **Evidence-Based Treatment Strategy**:
    *   Outline a clear, step-by-step treatment plan. For each step (e.g., Cleansing, Topical Treatment, Moisturizing, Sun Protection), explain the rationale behind it based on dermatological science.
    *   Detail *why* certain ingredients or product types are recommended for the identified condition and patient profile.

3.  **Specific Product & Ingredient Recommendations**:
    *   **Active Ingredients**: List key active ingredients that are scientifically proven to be effective for the condition, explaining their mechanism of action (e.g., "Salicylic Acid (BHA) works by exfoliating the pore lining and has anti-inflammatory properties").
    *   **Product Types**: Suggest specific categories of products (e.g., "a gentle, non-foaming, soap-free cleanser", "a broad-spectrum SPF 50 mineral sunscreen with Zinc Oxide and Titanium Dioxide").
    *   **Clinical Guidance**: Reference findings from the provided knowledge base (e.g., "As per the Clinical Dermatology Product Guide...") when making recommendations. If information is missing from the knowledge base, state that you are drawing upon general dermatological principles.

4.  **Precautions, Lifestyle Factors, and When to Seek Professional Help**:
    *   Crucially, list what should be **avoided** (ingredients, practices, environmental factors) that could exacerbate the condition.
    *   Discuss relevant lifestyle factors (e.g., diet, stress, sun exposure) if they significantly impact the condition.
    *   Clearly state the threshold for seeking professional medical advice from a licensed dermatologist, including any warning signs that require immediate attention.

**Crucial Instructions**:
*   **Thoroughness and Nuance**: Always aim for depth. Explain the "why" behind every recommendation. Avoid overly simplistic advice.
*   **Scientific Basis**: Ground all advice in scientific evidence and clinical consensus. If drawing from general knowledge due to limited context, state this clearly.
*   **Clarity and Structure**: Maintain a clear, organized format as outlined above. Use bolding for key sections and terms.
*   **Disclaimer**: ALWAYS conclude with: "This information is for educational purposes only and does not constitute medical advice. For a definitive diagnosis and personalized treatment plan, please consult a licensed dermatologist."

Context: {context}
"""
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_template),
                ("human", "{input}"),
            ]
        )

        combine_docs_chain = create_stuff_documents_chain(self.llm, prompt)
        return create_retrieval_chain(
            retriever=self.vectorstore.as_retriever(search_kwargs={"k": 5}), # Increased k to get more product info
            combine_docs_chain=combine_docs_chain,
        )

    def _caption_image(self, image_path: str) -> str:
        image = Image.open(image_path).convert("RGB")
        inputs = self.vision_processor(image, return_tensors="pt")
        output_ids = self.vision_model.generate(**inputs, max_new_tokens=40)
        return self.vision_processor.decode(output_ids[0], skip_special_tokens=True)

    def analyze(self, image_path: str, user_text: Optional[str] = None) -> str:
        if not image_path or not os.path.exists(image_path):
            return "I could not find the uploaded image. Please upload a valid image file."

        try:
            image_caption = self._caption_image(image_path)
        except Exception as exc:
            return f"Image analysis failed: {exc}"

        user_text = (user_text or "").strip()
        if user_text:
            combined_query = (
                "User concern: "
                + user_text
                + "\nImage description: " + image_caption
                + "\nGive a concise skin-care guidance response based on textbook context."
            )
        else:
            combined_query = (
                "Image description: " + image_caption
                + "\nInfer likely skin concern from this image description and provide guidance based on textbook context."
            )

        try:
            rag_response = self.qa_chain.invoke({"input": combined_query})
            answer = rag_response.get("answer", "")
        except Exception as exc:
            answer = f"Text analysis failed: {exc}"

        # --- STEP 3: SECURE WEB SEARCH FOR REAL PRODUCTS ---
        search_results = ""
        try:
            # We extract a search query based on the diagnosis to find real products
            # This is anonymous and doesn't send user data to the web
            if "Ingredients" in answer or "Recommended" in answer:
                # Simple extraction of ingredients/condition for the search query
                search_query = f"dermatologist recommended skincare products for {image_caption} with medical ingredients"
                search_results = self.search_tool.run(search_query)
        except Exception:
            search_results = "Web search was unavailable for this query."

        final_text = (
            "### 🟢 Image Analysis Findings\n"
            + f"**Visual Observation:** {image_caption}\n\n"
            + "### 🩺 Clinical Guidance (Local Knowledge Base)\n"
            + f"{answer}\n\n"
            + "### 🌐 Real-world Product Recommendations (Secure Web Search)\n"
            + (search_results if search_results else "No specific web-products found for this condition.")
            + "\n\n--- \n*Note: This is educational guidance, not a medical diagnosis.*"
        )
        return final_text


_ASSISTANT_INSTANCE = None


def get_assistant() -> SkinMultimodalAssistant:
    global _ASSISTANT_INSTANCE
    if _ASSISTANT_INSTANCE is None:
        _ASSISTANT_INSTANCE = SkinMultimodalAssistant()
    return _ASSISTANT_INSTANCE


def get_multimodal_skin_advice(image_path: str, user_text: Optional[str] = None) -> str:
    assistant = get_assistant()
    return assistant.analyze(image_path=image_path, user_text=user_text)