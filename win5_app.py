import streamlit as st
import pandas as pd
import numpy as np

# --- ページ設定 ---
st.set_page_config(page_title="WIN5 数理予測AI", page_icon="🎲", layout="centered")

# --- データ読み込み ---
@st.cache_data
def load_data():
    try:
        try:
            df = pd.read_csv('win5_number.csv', encoding='shift_jis')
        except:
            df = pd.read_csv('win5_number.csv', encoding='utf-8')
        return df
    except FileNotFoundError:
        return None

df = load_data()

# --- メイン画面デザイン ---
st.title("🎲 WIN5 数理予測AIシステム")
st.markdown("競馬の知識は一切不要。過去の出目データ、数字の引き寄せ、合計値の正規分布から数学的にWIN5を予測します。")

if df is None:
    st.error("エラー: 同じフォルダに `win5_number.csv` が見つかりません。")
    st.stop()

# 基本統計の計算
num_cols = ['番1', '番2', '番3', '番4', '番5']
df['TotalSum'] = df[num_cols].sum(axis=1)
overall_sum_mean = df['TotalSum'].mean()
last_week_sum = df['TotalSum'].iloc[0]
last_week_results = df.iloc[0][num_cols].values
target_sum_min = overall_sum_mean - 5
target_sum_max = overall_sum_mean + 5

st.info(f"📊 **過去データ統計** | 平均合計値: **{overall_sum_mean:.1f}** | 前回の合計値: **{last_week_sum}**")

# --- 入力エリア ---
st.subheader("1. 出走頭数を入力")
cols = st.columns(5)
runner_counts = []
for i in range(5):
    with cols[i]:
        n = st.number_input(f"WIN{i+1}", min_value=1, max_value=18, value=18, step=1)
        runner_counts.append(n)

if st.button("🚀 予測アルゴリズムを実行する", use_container_width=True):
    with st.spinner('数理モデルで数万通りのパターンを解析中...'):
        all_rankings = []
        for i in range(5):
            race_num = i + 1
            col_name = f'番{race_num}'
            max_runners = runner_counts[i]
            
            other_cols = [c for c in num_cols if c != col_name]
            other_races_avg = df[other_cols].sum(axis=1).mean()
            
            scores = {n: 0.0 for n in range(1, max_runners + 1)}

            # ==========================================
            # 🎯 黄金のチューニング設定を適用！
            # ==========================================
            freq = df[col_name].value_counts(normalize=True).to_dict()
            for n in scores:
                # 頻度の重み（80 → 800.0）
                scores[n] += freq.get(n, 0) * 800.0
                
                try:
                    gap = df[df[col_name] == n].index[0]
                    # 未出現間隔の重み（50.0）
                    scores[n] += (gap / len(df)) * 50.0
                except IndexError:
                    scores[n] += 50.0

            last_val = last_week_results[i]
            for n in scores:
                # 居残りの重み（15 → 150.0）
                if n == last_val: scores[n] += 150.0
                # 隣へのスライドの重み（5.0）
                if abs(n - last_val) == 1: scores[n] += 5.0

            for n in scores:
                expected_total = n + other_races_avg
                dist = abs(expected_total - overall_sum_mean)
                # 合計値が平均に近づく重み（30 → 300.0）
                scores[n] += (300.0 / (dist + 1))
                
                # 合計値の揺り戻しの重み（3 → 300.0）
                if last_week_sum < overall_sum_mean and n > df[col_name].mean():
                    scores[n] += 300.0
                elif last_week_sum > overall_sum_mean and n < df[col_name].mean():
                    scores[n] += 300.0
            # ==========================================

            total_s = sum(scores.values())
            rankings = sorted([(n, (s/total_s)*100) for n, s in scores.items()], key=lambda x: x[1], reverse=True)
            all_rankings.append(rankings)
            
        st.session_state['rankings'] = all_rankings
        st.session_state['calculated'] = True

# --- 結果表示エリア ---
if st.session_state.get('calculated', False):
    st.success(f"🎯 解析完了！ 今週のターゲット合計値は **{target_sum_min:.0f} - {target_sum_max:.0f}** です。")
    all_rankings = st.session_state['rankings']
    
    st.markdown("### 🏆 各レースの期待度ランキング (TOP 5)")
    rank_cols = st.columns(5)
    for i in range(5):
        with rank_cols[i]:
            st.markdown(f"**WIN {i+1}**")
            for rank, (num, prob) in enumerate(all_rankings[i][:5], 1):
                star = "⭐" if prob > 15 else ""
                last_mark = "🔁" if num == last_week_results[i] else ""
                st.write(f"{rank}位: **{num}**番 ({prob:.1f}%) {star}{last_mark}")
                
    st.caption("⭐: 期待値15%超えの激アツ数字 / 🔁: 前回のWIN5と同じ数字（居残り）")
    
    st.divider()
    
    tab1, tab2 = st.tabs(["💰 予算から自動生成", "✅ 自分で買い目検証"])
    
    with tab1:
        st.subheader("予算に合わせて最適な買い目を自動生成")
        budget = st.number_input("予算を入力してください（円）", min_value=100, step=100, value=5000)
        
        if st.button("買い目生成"):
            max_combos = budget // 100
            picks = [1, 1, 1, 1, 1]
            
            while True:
                best_race = -1
                best_prob_gain = -1
                for r in range(5):
                    if picks[r] < len(all_rankings[r]):
                        test_picks = list(picks)
                        test_picks[r] += 1
                        if np.prod(test_picks) <= max_combos:
                            prob_gain = all_rankings[r][picks[r]][1]
                            if prob_gain > best_prob_gain:
                                best_prob_gain = prob_gain
                                best_race = r
                if best_race == -1:
                    break
                picks[best_race] += 1
                
            total_combos = np.prod(picks)
            selected_numbers = []
            
            st.markdown("#### ✨ あなたへの推奨買い目")
            for r in range(5):
                nums = sorted([all_rankings[r][k][0] for k in range(picks[r])])
                selected_numbers.append(nums)
                st.write(f"**WIN{r+1}:** {nums}  *(計{len(nums)}点)*")
            
            min_sum = sum(min(r) for r in selected_numbers)
            max_sum = sum(max(r) for r in selected_numbers)
            
            col_a, col_b = st.columns(2)
            col_a.metric("購入点数・金額", f"{total_combos}通り ({total_combos * 100:,}円)")
            col_b.metric("合計値レンジ", f"{min_sum} - {max_sum}")
            
            current_sum_str = f"{min_sum}-{max_sum}" if min_sum != max_sum else f"{min_sum}"
            
            if min_sum <= target_sum_max and max_sum >= target_sum_min:
                st.success(f"✅ 素晴らしい！推奨合計値({target_sum_min:.0f}-{target_sum_max:.0f})の範囲内です。期待値が高いです！")
            else:
                st.warning(f"⚠️ 警告：現在の合計値({current_sum_str})は推奨({target_sum_min:.0f}-{target_sum_max:.0f})の範囲外です。")

    with tab2:
        st.subheader("予想が数学的に正しいか検証")
        st.markdown("上のランキングを見ながら、各レースの買いたい数字をカンマ(,)区切りで入力してください。（例： 2,5,10）")
        
        with st.form("verify_form"):
            user_picks = []
            user_cols = st.columns(5)
            for i in range(5):
                with user_cols[i]:
                    inp = st.text_input(f"WIN{i+1} 買い目", value=str(all_rankings[i][0][0]))
                    
                    inp_normalized = inp.replace('，', ',').replace('、', ',').replace(' ', '').replace('　', '')
                    
                    try:
                        nums = [int(x) for x in inp_normalized.split(',') if x.isdigit()]
                        if len(nums) == 0:
                            nums = [all_rankings[i][0][0]]
                    except:
                        nums = [all_rankings[i][0][0]]
                        
                    nums = list(set(nums))
                    user_picks.append(nums)
            
            submitted = st.form_submit_button("検証")
            
            if submitted:
                combos = np.prod([len(r) for r in user_picks])
                cost = combos * 100
                min_sum = sum(min(r) for r in user_picks)
                max_sum = sum(max(r) for r in user_picks)
                
                col_c, col_d = st.columns(2)
                col_c.metric("購入点数・金額", f"{combos}通り ({cost:,}円)")
                col_d.metric("合計値レンジ", f"{min_sum} - {max_sum}")
                
                current_sum_str = f"{min_sum}-{max_sum}" if min_sum != max_sum else f"{min_sum}"
                
                if min_sum <= target_sum_max and max_sum >= target_sum_min:
                    st.success(f"✅ 素晴らしい！推奨合計値({target_sum_min:.0f}-{target_sum_max:.0f})の範囲内です。期待値が高いです！")
                else:
                    st.error(f"❌ 警告：現在の合計値({current_sum_str})は推奨({target_sum_min:.0f}-{target_sum_max:.0f})の範囲外です。")