import gym
import numpy as np
if not hasattr(np,"bool8"):
    np.bool8=bool
import pickle as pkl
cliff_env=gym.make("CliffWalking-v0",render_mode="ansi")
NUMBER_OF_EPISODES=2000
q_table=np.zeros((48,4))
EPSILON=0.1
GAMMA=1
ALPHA=0.3
def policy(state,explore=0.0):
    action=np.argmax(q_table[state])
    if np.random.random()<=explore:
        action=np.random.randint(0,4)
    return action
for epsiode in range(NUMBER_OF_EPISODES):
    total_reward=0
    episode_length=0
    done=False
    state,_=cliff_env.reset()
    action=policy(state,EPSILON)
    while not done:
        next_state,reward,done,truncated,info=cliff_env.step(action)
        next_action=policy(next_state,EPSILON)
        q_table[state][action]+=ALPHA * (reward + GAMMA * np.max(q_table[next_state])- q_table[state][action])
        state=next_state
        action=next_action
        total_reward+=reward
        episode_length+=1
    print(f"Episode : {epsiode} , Total Reward : {total_reward} , Episode Length : {episode_length}")
cliff_env.close()
pkl.dump(q_table,open("q_table_qlearning.pkl","wb"))