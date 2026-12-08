
import streamlit as st


def render_login():

    st.markdown("""
        <style>
        .stApp {
            background: linear-gradient(135deg, #07111f, #101f38, #07111f);
            color: white;
        }

        .login-title {
            text-align: center;
            color: #22d3ee;
            font-size: 42px;
            font-weight: bold;
        }

        .login-subtitle {
            text-align: center;
            color: #b8c7dc;
            font-size: 16px;
        }

        div.stButton > button {
            background: linear-gradient(90deg, #2563eb, #06b6d4);
            color: white;
            border: none;
            border-radius: 10px;
            width: 100%;
            height: 45px;
            font-weight: bold;
        }

        div.stButton > button:hover {
            border: 1px solid #22d3ee;
            color: white;
        }
        </style>
    """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)

    left, center, right = st.columns([1, 1.5, 1])

    with center:
        st.markdown(
            '<div class="login-title">🛡️ MalCL</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="login-subtitle">'
            'Malware Intelligence & Continual Learning Platform'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("### Welcome Back")
        st.write("Sign in to access your MalCL workspace.")

        username = st.text_input(
            "Username or Email",
            placeholder="Enter your username"
        )

        password = st.text_input(
            "Password",
            type="password",
            placeholder="Enter your password"
        )

        if st.button("LOGIN", use_container_width=True):

            if username.strip() and password:
                st.session_state.logged_in = True
                st.session_state.username = username
                st.rerun()

            else:
                st.error("Please enter both username and password.")

        st.markdown("<br>", unsafe_allow_html=True)

        st.caption(
            "DETECT  •  LEARN  •  ADAPT"
        )

        st.caption(
            "Sample project login — any non-empty credentials work."
        )
