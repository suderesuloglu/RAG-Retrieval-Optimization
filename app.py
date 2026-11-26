
import gradio as gr
from retrieval import RetrievalEngine

engine = RetrievalEngine()

demo = gr.Interface(
    fn=engine.search,
    inputs=[
        gr.Textbox(
            label="Scientific Search Query",
            lines=2
        ),
        gr.Dropdown(
            choices=[
                "BM25",
                "Dense Retrieval",
                "Fixed Hybrid",
                "Adaptive Hybrid"
            ],
            value="Adaptive Hybrid",
            label="Retrieval Method"
        ),
        gr.Slider(
            1, 10, value=5, step=1,
            label="Number of Results"
        )
    ],
    outputs=gr.Markdown(),
    title="RAG Retrieval Optimization",
    description=(
        "Scientific document retrieval "
        "with adaptive hybrid ranking."
    ),
    examples=[
        ["Vitamin D and immune system",
         "Adaptive Hybrid", 5],
        ["Cancer treatment and stem cells",
         "Fixed Hybrid", 5]
    ]
)

if __name__ == "__main__":
    demo.launch()
