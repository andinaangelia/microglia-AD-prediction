import streamlit as st
import pandas as pd

from model_utils import (
    load_models,
    predict_donors,
    validate_predictions
)

from validation import validate_expression_data
from preprocessing import prepare_model_input


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Microglia AD Prediction",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. MODEL INITIALIZATION
# ============================================================

@st.cache_resource
def get_models():
    """Load and cache both trained prediction pipelines."""
    return load_models()


# ============================================================
# 3. HEADER
# ============================================================

st.title("🧬 Microglia AD Prediction")

st.markdown(
    """
    A donor-level machine learning application for predicting
    Alzheimer's disease (AD) versus Control status using
    microglial gene expression profiles.

    **Primary model:** Random Forest  
    **Secondary model:** Elastic Net
    """
)

st.warning(
    """
    **Research prototype only.**

    This application is intended for research and exploratory
    analysis. Predictions are not clinical diagnoses and must
    not be interpreted as individual clinical risk.
    """
)

st.divider()


# ============================================================
# 4. SIDEBAR — PROJECT INFORMATION
# ============================================================

with st.sidebar:

    st.header("About the project")

    st.markdown(
        """
        **Prediction task**

        Binary classification:
        - Control (0)
        - Alzheimer's disease (1)

        **Prediction unit**

        One donor per row.

        **Input data**
        - 61,497 Ensembl gene features
        - edgeR TMM-normalized log2-CPM
        - Donor-level pseudobulk expression

        **Models**
        - Random Forest
        - Elastic Net
        """
    )

    st.divider()

    st.caption(
        "Microglia AD Prediction | Version 1.0.0"
    )


# ============================================================
# 5. INPUT REQUIREMENTS
# ============================================================

with st.expander("Input data requirements", expanded=True):

    st.markdown(
        """
        Upload a CSV file containing **donor-level pseudobulk
        expression data**.

        | Requirement | Description |
        |---|---|
        | Rows | One donor per row |
        | Identifier | `donor_id` |
        | Gene features | 61,497 Ensembl gene IDs |
        | Normalization | edgeR TMM-normalized log2-CPM |
        | Optional metadata | `dataset_id`, `sex` |

        **Important:**
        - Gene columns must use Ensembl gene IDs.
        - All required genes must be present.
        - Gene expression values must be numeric and finite.
        - Gene columns can be in any order; the application
          aligns them to the training feature order.
        - Do not upload raw counts or single-cell expression data.
        - Do not include a disease-label column as a model input.
        """
    )

    st.caption(
        "The application checks the file structure and numerical "
        "values. It cannot independently verify whether the input "
        "was actually normalized using edgeR TMM."
    )


# ============================================================
# 6. DATA UPLOAD
# ============================================================

st.header("1. Upload expression data")

uploaded_file = st.file_uploader(
    "Choose a donor-level expression CSV file",
    type=["csv"],
    help="Upload a CSV containing donor IDs and 61,497 Ensembl gene features."
)

if uploaded_file is None:

    st.info("Upload a CSV file to begin.")

else:

    # --------------------------------------------------------
    # Read uploaded CSV
    # --------------------------------------------------------

    try:

        input_df = pd.read_csv(
            uploaded_file,
            low_memory=False
        )

        if input_df.empty:
            st.error("The uploaded CSV contains no data.")

        else:

            st.success("CSV file uploaded successfully.")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Donors",
                    f"{len(input_df):,}"
                )

            with col2:
                st.metric(
                    "Columns",
                    f"{len(input_df.columns):,}"
                )

            with col3:
                st.metric(
                    "Required genes",
                    "61,497"
                )

            st.subheader("Data preview")

            st.dataframe(
                input_df.iloc[:5, :10],
                use_container_width=True
            )

            st.caption(
                "Preview shows the first five donors and first ten columns."
            )

            # ------------------------------------------------
            # Validate input
            # ------------------------------------------------

            st.header("2. Validate input data")

            with st.spinner("Checking input data..."):

                is_valid, errors, warnings, _ = (
                    validate_expression_data(input_df)
                )

            if warnings:

                for warning in warnings:
                    st.warning(warning)

            if not is_valid:

                st.error("Input validation failed.")

                for error in errors:
                    st.write(f"- {error}")

            else:

                st.success(
                    "Input validation passed. "
                    "Required features and donor identifiers are valid."
                )

                # --------------------------------------------
                # Confirm input normalization
                # --------------------------------------------

                st.header("3. Generate predictions")

                normalization_confirmed = st.checkbox(
                    """
                    I confirm that the uploaded data contains
                    donor-level pseudobulk expression values
                    normalized using edgeR TMM and transformed
                    to log2-CPM.
                    """
                )

                if not normalization_confirmed:

                    st.info(
                        "Confirm the input format before generating predictions."
                    )

                else:

                    predict_button = st.button(
                        "Generate predictions",
                        type="primary",
                        use_container_width=True
                    )

                    if predict_button:

                        try:

                            with st.spinner(
                                "Loading models and generating predictions..."
                            ):

                                # Prepare model input
                                donor_ids, X = prepare_model_input(
                                    input_df
                                )

                                # Load trained models
                                models = get_models()

                                # Generate predictions
                                predictions = predict_donors(
                                    X=X,
                                    donor_ids=donor_ids,
                                    models=models
                                )

                                # Validate prediction output
                                output_valid, output_errors = (
                                    validate_predictions(
                                        results=predictions,
                                        expected_donors=len(donor_ids)
                                    )
                                )

                            if not output_valid:

                                st.error(
                                    "Prediction output validation failed."
                                )

                                for error in output_errors:
                                    st.write(f"- {error}")

                            else:

                                st.success(
                                    "Predictions generated successfully."
                                )

                                # ====================================
                                # 7. RESULTS SUMMARY
                                # ====================================

                                st.divider()

                                st.header("4. Prediction results")

                                rf_ad = (
                                    predictions[
                                        "Random Forest_prediction"
                                    ] == "AD"
                                ).sum()

                                en_ad = (
                                    predictions[
                                        "Elastic Net_prediction"
                                    ] == "AD"
                                ).sum()

                                agreement = (
                                    predictions[
                                        "Random Forest_prediction"
                                    ]
                                    ==
                                    predictions[
                                        "Elastic Net_prediction"
                                    ]
                                ).sum()

                                total_donors = len(predictions)

                                agreement_percentage = (
                                    agreement / total_donors * 100
                                )

                                # Summary metrics
                                col1, col2, col3, col4 = st.columns(4)

                                with col1:
                                    st.metric(
                                        "Total donors",
                                        f"{total_donors:,}"
                                    )

                                with col2:
                                    st.metric(
                                        "RF predicted AD",
                                        f"{rf_ad:,}",
                                        f"{rf_ad / total_donors * 100:.1f}%"
                                    )

                                with col3:
                                    st.metric(
                                        "EN predicted AD",
                                        f"{en_ad:,}",
                                        f"{en_ad / total_donors * 100:.1f}%"
                                    )

                                with col4:
                                    st.metric(
                                        "Model agreement",
                                        f"{agreement_percentage:.1f}%"
                                    )

                                # ====================================
                                # 8. MODEL COMPARISON
                                # ====================================

                                st.subheader("Model comparison")

                                comparison_df = pd.DataFrame(
                                    {
                                        "Model": [
                                            "Random Forest",
                                            "Elastic Net"
                                        ],
                                        "Predicted AD": [
                                            rf_ad,
                                            en_ad
                                        ],
                                        "Predicted Control": [
                                            total_donors - rf_ad,
                                            total_donors - en_ad
                                        ]
                                    }
                                )

                                st.dataframe(
                                    comparison_df,
                                    hide_index=True,
                                    use_container_width=True
                                )

                                st.caption(
                                    "Model agreement indicates the proportion "
                                    "of donors receiving the same predicted "
                                    "class from both models. Agreement does "
                                    "not establish prediction correctness."
                                )

                                # ====================================
                                # 9. DONOR-LEVEL RESULTS
                                # ====================================

                                st.subheader("Donor-level predictions")

                                st.markdown(
                                    """
                                    The AD score represents the model-estimated
                                    probability assigned to the AD class.
                                    It is not a clinical risk estimate.
                                    """
                                )

                                st.dataframe(
                                    predictions,
                                    hide_index=True,
                                    use_container_width=True
                                )

                                # ====================================
                                # 10. DOWNLOAD RESULTS
                                # ====================================

                                st.subheader("Export results")

                                csv_data = predictions.to_csv(
                                    index=False
                                ).encode("utf-8")

                                st.download_button(
                                    label="Download prediction results (CSV)",
                                    data=csv_data,
                                    file_name="microglia_AD_predictions.csv",
                                    mime="text/csv",
                                    use_container_width=True
                                )

                        except Exception as e:

                            st.error(
                                "An error occurred while generating predictions."
                            )

                            st.exception(e)

    except Exception as e:

        st.error("Unable to read the uploaded CSV file.")

        st.exception(e)


# ============================================================
# 11. FOOTER
# ============================================================

st.divider()

st.caption(
    """
    Microglia AD Prediction | Research Prototype

    Developed for exploratory analysis of donor-level microglial
    transcriptomic profiles. Not intended for clinical use.
    """
)
