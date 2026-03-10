import streamlit as st
import json
import os
import glob

st.set_page_config(page_title="Rollout Viewer", layout="wide")
st.title("AgentGym-RL Rollout Viewer")

LOG_DIR = os.path.join(os.path.dirname(__file__), "saves/test/executer_logs")

# Sidebar: step + file selection
steps = sorted(os.listdir(LOG_DIR), key=lambda x: int(x.replace("step", "")))
selected_step = st.sidebar.selectbox("Training Step", steps)

step_dir = os.path.join(LOG_DIR, selected_step)
files = sorted(glob.glob(f"{step_dir}/*.json"), key=lambda x: int(os.path.basename(x).replace(".json", "")))
selected_file = st.sidebar.selectbox("GPU / File", [os.path.basename(f) for f in files])

with open(os.path.join(step_dir, selected_file)) as f:
    trajectories = json.load(f)

# Sidebar: trajectory selector with reward preview
st.sidebar.markdown("---")
st.sidebar.markdown("### Trajectories")
traj_labels = [f"[{i}] item={t['item_id']}  reward={t['reward']}" for i, t in enumerate(trajectories)]
selected_idx = st.sidebar.radio("Select trajectory", range(len(traj_labels)), format_func=lambda i: traj_labels[i])

traj = trajectories[selected_idx]
convs = traj["conversations"]

# Header
col1, col2, col3 = st.columns(3)
col1.metric("Item ID", traj["item_id"])
col2.metric("Reward", traj["reward"])
col3.metric("Turns", len(convs))

# Count invalid actions
invalid_count = sum(1 for c in convs if c["role"] == "user" and "No known action matches" in c["content"])
st.caption(f"Invalid actions: {invalid_count} / {len([c for c in convs if c['role'] == 'assistant'])} turns")

st.markdown("---")

# Render conversation
for i, msg in enumerate(convs):
    role = msg["role"]
    content = msg["content"]

    if role == "user":
        is_error = "No known action matches" in content
        is_system = i == 0  # first message is always the system prompt

        if is_system:
            with st.expander("System Prompt", expanded=False):
                st.markdown(f"```\n{content}\n```")
            continue

        bg = "#2d0000" if is_error else "#1a1a2e"
        label = "❌ ENV (invalid action)" if is_error else "🌍 ENV"
        st.markdown(
            f'<div style="background:{bg};padding:10px 14px;border-radius:8px;margin:4px 0">'
            f'<small style="color:#aaa">{label}</small><br>'
            f'<span style="color:#eee;white-space:pre-wrap">{content}</span></div>',
            unsafe_allow_html=True,
        )

    elif role == "assistant":
        # Split into Thought and Action
        thought, action = "", content
        if "Thought:" in content and "Action:" in content:
            parts = content.split("Action:", 1)
            thought = parts[0].replace("Thought:", "").strip()
            action = parts[1].strip()
        elif "Thought:" in content:
            thought = content.replace("Thought:", "").strip()
            action = ""

        st.markdown(
            f'<div style="background:#0d2137;padding:10px 14px;border-radius:8px;margin:4px 0">'
            f'<small style="color:#aaa">🤖 AGENT</small><br>'
            + (f'<span style="color:#8ec6f0"><b>Thought:</b> {thought}</span><br>' if thought else "")
            + (f'<span style="color:#f0c060"><b>Action:</b> {action}</span>' if action else f'<span style="color:#eee;white-space:pre-wrap">{content}</span>')
            + "</div>",
            unsafe_allow_html=True,
        )
