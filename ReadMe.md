# BPS using Deep-learning

This project contains several business process Simulators in order to compare them on their perfromance regarding certain metrics.

Each Simulator has its own folder, they are mostly independent from each other. 
All contain a jupyter notebook that runs the training simulation and evaluation.


## Description 

* AgentSimulator: The Agentsimulator only contains jupyter notebook, the other code has to be pulled from its github page.
* Evaluation: Contains metrics.py, which offers the evaulation methods to all simulators
* event_logs: Contanis central methods for retreiving and adapting event logs. the logs themself (BPI17 and BPI12) have to be added * from the website in a .xes format.
* Hybrid: contains the Hybrid Simulator
* Modular: contains the Modular Simulator, including neurosymbolic variants
* results: is the folder where each simulator drops is evaluation results.
* Simod: contains the Simod Simulator
* Stochastic: contains the Stochastic Simulator
* overview.ipynd: Notebook to check and compare the results of different Simulators, and also the properties of the log and discovered nets (Stochastic, Simod)

## Getting Started

1. Download the event logs (too big for github) as event_logs/bpi12.xes and event_logs/bpi17.xes and unzip:
    https://data.4tu.nl/articles/dataset/BPI_Challenge_2012/12689204
    https://data.4tu.nl/articles/dataset/BPI_Challenge_2017/12696884

2. install AgentSimulator (if needed), clone into 'Agentsim/repo' and intstall environment from its requirements.txt in 'Agentsim/venv'
    https://github.com/lukaskirchdorfer/agentsimulator

* in AgentSimulator source/train_test_split.py, add df_train_big = df_train after the two 'rename' lines (line 79), otherwise the run will fail

```
    cd Agentsim
    git clone https://github.com/lukaskirchdorfer/AgentSimulator repo
    python3.11 -m venv venv
    venv/bin/pip install -r repo/requirements.txt
```

3. install Simod (if needed), see https://github.com/AutomatedProcessImprovement/Simod for Details. This Project uses Simod 5.2.1.
Simods environment must be in the folder Simod/simod_env/venv



Simod needs Java for its split miner, Unpack Java Runtime Env into Simod/simod_env/jre, I used Java 17(Simod asks for Java 1.8)

### Dependencies
This was developed and run on Linux, Python 3.11 and 32 GB RAM
GPU is recommended for tensorflow (Hybrid) and pytorch (Modular)

main, AgentSimulator and Simod run on different environments


### Installing
install the main environment:


```
    python3.11 -m venv venv
    venv/bin/pip install -r requirements.txt
    sudo apt install mona
```
mona is needed for the 'Rules' variant 

### Executing program
1. Go to the Simulator of your choice and open its notebook
2. Adapt the 'runs' varaible, depending on which log you want to simulate
3. Adapt other possible variables such as 'variants', a variant specific value or 'file_name'
4. Run the notebook, from top to bottom. Training and Simulation can take a while.
5. Artifacts from training are saved in the 'models' folder (except for AgentSim its 'Agentsim/repo/simulated_data' and 'Agentsim/real_event_logs')
6. Simulated logs (the default is 10 simulations) are save in the 'output' folder
7. Evaluation results from each simulator are saved in the 'results' folder
8. Run the first cell in overview.ipynb and then the last cell to compare the evaluation of Simulators

## Simulation

Files in the models and ouput folders get overwritten when the simulator runs again. To keep models or logs, just rename the folder e.g. 'output_backup'.

After one full run of each simulation notebook (after artifacts and logs are created), each cell can be run independently from the others. Even after a restart, but then the configuration cell (first cell) has to run first.

Hybrid and Modulars version that require a petri net, use the net discovered by Stochastic (in Stochastic/models/'log_name'/process_net.pnml). So Stochastic has to run first.

Agensimulator: The central orchestration is forced, because the control flow suffers a lot otherwise. This leads to a slightly worse timing, but that wasn't the focus.

Modular variants are just addtions to Modular. If Modular hasnt been trained, the variants call the training. If it has been trained the varaints just retrain whats necessary, e.g. the controll flow transformer.
In order to run a variant of Modular, it has to be specified in the first cell of the Modular_variants notebook. For the ngram and the rules variant, the respective 'n' or the rule thresholds can be adapted. 
The 'dropout' variant doesn't retrain Modular, so the training cell has to be skipped.


## Authors

Clemens Theisen
clemens.theisen@tum.de


## Acknowledgments
RIMS: https://github.com/francescameneghello/RIMS_tool
DeepSimulator: https://github.com/AdaptiveBProcess/DeepSimulator
pm4py:https://github.com/process-intelligence-solutions/pm4py
PyTorhc: https://github.com/pytorch/examples
ifl-tpp: https://github.com/shchur/ifl-tpp
Decision-aware suffix prediction: https://github.com/henryk-mustroph/decision_aware_suffix_prediction_framework
PyDream:https://github.com/Julian-Theis/PyDREAM
DIFF-ERO: https://github.com/JohannesDeSmedt/differentiable-er
NeSy suffix prediction: https://github.com/axelmezini/nesy-suffix-prediction-dfa
AgentSimulator: https://github.com/lukaskirchdorfer/agentsimulator
Simod: https://github.com/AutomatedProcessImprovement/Simod
