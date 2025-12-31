import gym
import pickle
import numpy as np
if not hasattr(np, "bool8"):
    np.bool8 = bool
cliff_env=gym.make("CliffWalking-v0", render_mode="ansi")
NUM_EPISODES=1000
EPSILON=0.001
ALPHA=0.15
GAMMA=0.9
q_table=np.zeros((48,4))
def policy(state,explore=0.0):
    action=np.argmax(q_table[state])
    if np.random.random()<=explore:
        action=np.random.randint(0,4)
    return action  
for episode in range(NUM_EPISODES): 
    done=False 
    total_reward=0
    episode_length=0
    state,_=cliff_env.reset()
   
    action=policy(state,EPSILON)
    while not done:
        new_state,reward,done,trauncated,info=cliff_env.step(action)
        next_action=policy(new_state,EPSILON)
        q_table[state][action]+=ALPHA * (reward + GAMMA * q_table[new_state][next_action] - q_table[state][action])
        state=new_state
        action=next_action
        total_reward+=reward
        episode_length+=1
    print(f"Episode : {episode} , Total Reward : {total_reward} , Episode Length : {episode_length}")
pickle.dump(q_table,open("q_table.pkl","wb"))
print("Training Completed")
cliff_env.close()
    
    