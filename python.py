import streamlit as st
import pandas as pd
import numpy as np
import docx2txt
from google import genai
from google.genai.errors import APIError
from io import BytesIO

# --- CẤU HÌNH STREAMLIT ---
st.set_page_config(
    page_title="App Đánh giá Phương án Kinh doanh",
    layout="wide"
)

st.title("Ứng dụng Đánh giá Hiệu quả Dự án Đầu tư 📈")
st.markdown("Sử dụng AI để trích xuất thông tin, xây dựng dòng tiền và tính toán các chỉ số NPV, IRR, PP, DPP.")

# --- KHAI BÁO CÁC HÀM XỬ LÝ (SỬ DỤNG CACHING) ---

@st.cache_data
def extract_text_from_docx(uploaded_file):
    """Trích xuất nội dung văn bản từ file Word (.docx) đã tải lên."""
    try:
        # docx2txt hoạt động tốt nhất với file có thể đọc trực tiếp (BytesIO)
        return docx2txt.process(uploaded_file)
    except Exception as e:
        st.error(f"Lỗi khi đọc file Word: {e}")
        return None

# --- CHỨC NĂNG 1: TRÍCH XUẤT DỮ LIỆU BẰNG AI ---
def extract_financial_data(doc_text, api_key):
    """Sử dụng Gemini AI để lọc các thông số dự án từ văn bản."""
    try:
        client = genai.Client(api_key=api_key)
        model_name = 'gemini-2.5-flash'
        
        # Yêu cầu AI trích xuất và định dạng dữ liệu đầu ra là JSON
        prompt = f"""
        Bạn là một chuyên gia phân tích tài chính. Hãy trích xuất các thông tin sau từ nội dung văn bản về dự án kinh doanh được cung cấp:
        1. Vốn đầu tư ban đầu (Initial Investment - Vốn đầu tư 30 tỷ)
        2. Dòng đời dự án (Project Life, tính bằng năm)
        3. Doanh thu hàng năm (Annual Revenue)
        4. Chi phí hoạt động hàng năm (Annual Operating Cost, không bao gồm Khấu hao và Lãi vay)
        5. Tỷ lệ Chi phí Vốn (WACC, tính bằng %)
        6. Thuế suất Thu nhập Doanh nghiệp (Tax Rate, tính bằng %)
        
        Nếu giá trị không được tìm thấy rõ ràng, hãy ghi là "N/A".
        
        Nội dung văn bản:
        ---
        {doc_text}
        ---
        
        Đầu ra BẮT BUỘC phải là một đối tượng JSON DUY NHẤT có cấu trúc như sau:
        {{
            "von_dau_tu": <số tiền, VD: 30000000000>,
            "dong_doi": <số năm, VD: 10>,
            "doanh_thu": <số tiền/năm, VD: 3500000000>,
            "chi_phi": <số tiền/năm, VD: 2000000000>,
            "wacc": <phần trăm, VD: 0.13>,
            "thue_suat": <phần trăm, VD: 0.20>
        }}
        """

        response = client.models.generate_content(
            model=model_name,
            contents=prompt
        )
        
        # Xử lý chuỗi JSON trả về
        json_string = response.text.strip().replace("```json", "").replace("```", "").strip()
        import json
        return json.loads(json_string)

    except APIError as e:
        st.error(f"Lỗi gọi Gemini API: Vui lòng kiểm tra Khóa API hoặc giới hạn sử dụng. Chi tiết lỗi: {e}")
        return None
    except json.JSONDecodeError:
        st.error("Lỗi: AI không trả về định dạng JSON hợp lệ. Vui lòng thử lại hoặc điều chỉnh prompt.")
        st.info(f"Phản hồi thô của AI: {response.text}")
        return None
    except Exception as e:
        st.error(f"Đã xảy ra lỗi không xác định khi trích xuất: {e}")
        return None


# --- CHỨC NĂNG 2 & 3: XÂY DỰNG DÒNG TIỀN VÀ TÍNH TOÁN CHỈ SỐ ---

@st.cache_data
def analyze_project(params):
    """
    Xây dựng bảng dòng tiền và tính toán NPV, IRR, PP, DPP.
    Các tham số phải ở dạng số (ví dụ: WACC: 0.13)
    """
    
    # 1. Khai báo các biến
    I = params['von_dau_tu']
    N = int(params['dong_doi'])
    R = params['doanh_thu']
    C = params['chi_phi']
    WACC = params['wacc']
    T = params['thue_suat']
    
    # 2. Xây dựng Bảng Dòng tiền (Cash Flow)
    
    # Khấu hao hàng năm (Phương pháp đường thẳng)
    # Giả định Giá trị thanh lý (Salvage Value) bằng 0
    D = I / N
    
    years = list(range(0, N + 1))
    df_cf = pd.DataFrame(index=years)
    df_cf.index.name = 'Năm'
    
    # Khởi tạo Dòng tiền đầu tư ban đầu (Năm 0)
    df_cf.loc[0, 'Vốn đầu tư ban đầu'] = -I
    
    # Lặp qua các năm hoạt động (từ Năm 1 đến Năm N)
    for year in range(1, N + 1):
        df_cf.loc[year, 'Doanh thu'] = R
        df_cf.loc[year, 'Chi phí (Trừ Khấu hao)'] = C
        df_cf.loc[year, 'Khấu hao'] = D
        
        # Lợi nhuận trước Thuế (EBT = R - C - D)
        EBT = R - C - D
        df_cf.loc[year, 'Lợi nhuận trước thuế (EBT)'] = EBT
        
        # Thuế TNDN (Tax = EBT * T). Nếu EBT < 0, thuế = 0
        Tax = max(0, EBT) * T
        df_cf.loc[year, 'Thuế (Tax)'] = Tax
        
        # Lợi nhuận sau Thuế (EAT = EBT - Tax)
        EAT = EBT - Tax
        df_cf.loc[year, 'Lợi nhuận sau thuế (EAT)'] = EAT
        
        # Dòng tiền Thuần (CF = EAT + D)
        CF = EAT + D
        df_cf.loc[year, 'Dòng tiền Thuần (CF)'] = CF
        
    # Xử lý Năm 0 cho các cột không liên quan
    df_cf.fillna(0, inplace=True)
    
    # Cột Dòng tiền Thuần (CF) cuối cùng
    df_cf.loc[0, 'Dòng tiền Thuần (CF)'] = -I
    
    # 3. Tính toán Các chỉ số đánh giá
    
    # Dãy Dòng tiền Thuần (CF) cho tính toán NPV/IRR
    cf_series = df_cf['Dòng tiền Thuần (CF)'].values
    
    # a. NPV (Net Present Value)
    NPV = np.npv(WACC, cf_series)
    
    # b. IRR (Internal Rate of Return)
    try:
        IRR = np.irr(cf_series)
    except ValueError:
        IRR = np.nan # Không thể tính nếu dòng tiền không đổi dấu
    
    # c. PP (Payback Period - Thời gian hoàn vốn không chiết khấu)
    cumulative_cf = np.cumsum(cf_series)
    payback_year = N
    for i in range(1, N + 1):
        if cumulative_cf[i] >= 0:
            # Năm trước khi hoàn vốn
            year_before = i - 1
            # Giá trị cần bù đắp
            amt_needed = -cumulative_cf[year_before] 
            # Dòng tiền năm hiện tại
            cf_current = cf_series[i]
            PP = year_before + (amt_needed / cf_current)
            payback_year = PP
            break
        
    # d. DPP (Discounted Payback Period - Thời gian hoàn vốn có chiết khấu)
    discount_factors = 1 / (1 + WACC)**df_cf.index
    df_cf['Dòng tiền Chiết khấu (DCF)'] = df_cf['Dòng tiền Thuần (CF)'] * discount_factors
    
    cumulative_dcf = df_cf['Dòng tiền Chiết khấu (DCF)'].cumsum()
    dpp_year = N
    for i in range(1, N + 1):
        if cumulative_dcf[i] >= 0:
            year_before = i - 1
            amt_needed = -cumulative_dcf[year_before]
            dcf_current = df_cf.loc[i, 'Dòng tiền Chiết khấu (DCF)']
            DPP = year_before + (amt_needed / dcf_current)
            dpp_year = DPP
            break
    
    # Định dạng kết quả tính toán
    results = {
        'NPV': NPV,
        'IRR': IRR,
        'PP': payback_year,
        'DPP': dpp_year
    }
    
    return df_cf, results


# --- CHỨC NĂNG 4: PHÂN TÍCH CHỈ SỐ BẰNG AI ---
def get_analysis_from_ai(results, wacc, api_key):
    """Sử dụng Gemini AI để phân tích các chỉ số tài chính của dự án."""
    try:
        client = genai.Client(api_key=api_key)
        model_name = 'gemini-2.5-flash'
        
        # Chuẩn bị dữ liệu cho AI
        result_text = f"""
        NPV (Giá trị hiện tại ròng): {results['NPV']:,.0f} VND
        IRR (Tỷ suất sinh lời nội bộ): {results['IRR'] * 100:.2f}%
        PP (Thời gian hoàn vốn): {results['PP']:.2f} năm
        DPP (Thời gian hoàn vốn chiết khấu): {results['DPP']:.2f} năm
        WACC (Chi phí vốn): {wacc * 100:.2f}%
        """
        
        prompt = f"""
        Bạn là chuyên gia phân tích dự án đầu tư. Dựa trên các chỉ số hiệu quả dự án sau, hãy đưa ra nhận xét ngắn gọn (khoảng 2-3 đoạn) và kết luận về khả năng chấp nhận hay từ chối dự án.
        
        Tiêu chí đánh giá:
        1. NPV > 0: Chấp nhận dự án.
        2. IRR > WACC: Chấp nhận dự án.
        3. PP và DPP nhỏ hơn dòng đời dự án (tối đa 10 năm): Dự án có tính thanh khoản tốt.
        
        Dữ liệu cần phân tích:
        ---
        {result_text}
        ---
        """

        response = client.models.generate_content(
            model=model_name,
            contents=prompt
        )
        return response.text

    except APIError as e:
        return f"Lỗi gọi Gemini API: {e}"
    except Exception as e:
        return f"Đã xảy ra lỗi không xác định khi yêu cầu AI: {e}"

# --- GIAO DIỆN STREAMLIT ---

# 0. Khóa API
st.sidebar.title("Cấu hình API")
api_key = st.sidebar.text_input(
    "Nhập Khóa API (Google Gemini)",
    type="password"
)
st.sidebar.markdown("*(Tìm khóa API tại Google AI Studio)*")

# 1. Tải File
uploaded_file = st.file_uploader(
    "1. Tải file Word (.docx) chứa Phương án Kinh doanh",
    type=['docx']
)

if uploaded_file is not None:
    # 1.1 Trích xuất văn bản thô
    doc_text = extract_text_from_docx(uploaded_file)
    if doc_text:
        st.subheader("Nội dung Văn bản Thô đã Trích xuất")
        st.code(doc_text[:1000] + "...", language='text')

        # 1.2 Nút bấm để lọc dữ liệu
        if st.button("2. Lọc Dữ liệu Dự án bằng AI 🤖"):
            if not api_key:
                st.error("Vui lòng nhập Khóa API để thực hiện trích xuất dữ liệu.")
            else:
                with st.spinner("Đang gửi dữ liệu thô và chờ AI trích xuất thông tin..."):
                    
                    # 1.3 Lọc dữ liệu
                    financial_params = extract_financial_data(doc_text, api_key)
                    
                    if financial_params:
                        st.session_state['financial_params'] = financial_params
                        
                        st.success("Trích xuất dữ liệu thành công! ✅")
                        st.subheader("3. Thông số Dự án đã Lọc")
                        
                        # Hiển thị thông số đã lọc
                        df_params = pd.DataFrame(
                            list(financial_params.items()), 
                            columns=['Chỉ tiêu', 'Giá trị']
                        )
                        df_params['Diễn giải'] = [
                            'VND', 'Năm', 'VND/năm', 'VND/năm', 'Lãi suất', 'Thuế suất'
                        ]
                        st.dataframe(df_params, hide_index=True)


# --- PHẦN TÍNH TOÁN (Chỉ thực hiện sau khi đã lọc được tham số) ---
if 'financial_params' in st.session_state:
    params = st.session_state['financial_params']
    
    # Kiểm tra tính hợp lệ của tham số
    is_valid = all(isinstance(v, (int, float)) and v != "N/A" for v in params.values())
    
    if is_valid:
        # 2. Xây dựng Bảng Dòng tiền & 3. Tính toán chỉ số
        df_cash_flow, results = analyze_project(params)
        
        st.divider()
        st.subheader("4. Bảng Dòng tiền Thuần (Cash Flow) của Dự án 💰")
        st.dataframe(df_cash_flow.style.format({
            col: '{:,.0f}' for col in df_cash_flow.columns
        }), use_container_width=True)
        
        st.divider()
        st.subheader("5. Kết quả Đánh giá Hiệu quả Dự án 🌟")

        col1, col2, col3, col4 = st.columns(4)
        
        col1.metric("NPV (Giá trị hiện tại ròng)", f"{results['NPV']:,.0f} VND")
        col2.metric("IRR (Tỷ suất sinh lời nội bộ)", f"{results['IRR'] * 100:.2f}%")
        col3.metric("PP (Thời gian hoàn vốn)", f"{results['PP']:.2f} năm")
        col4.metric("DPP (Hoàn vốn có chiết khấu)", f"{results['DPP']:.2f} năm")

        # 4. Yêu cầu AI Phân tích
        if st.button("6. Yêu cầu AI Phân tích Chỉ số Hiệu quả"):
            if not api_key:
                st.error("Vui lòng nhập Khóa API để yêu cầu AI phân tích.")
            else:
                with st.spinner('Đang gửi dữ liệu và chờ AI phân tích...'):
                    analysis = get_analysis_from_ai(results, params['wacc'], api_key)
                    st.markdown("**Kết quả Phân tích từ Gemini AI:**")
                    st.info(analysis)
    else:
        st.error("Các tham số đã trích xuất không hợp lệ (ví dụ: thiếu giá trị hoặc giá trị không phải là số). Vui lòng kiểm tra file Word.")
