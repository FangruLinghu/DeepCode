source $WORK/python_venvs/deepcode/bin/activate

module load cuda/12.6
module load gcc/13.2.0
module load python3/3.11.8

python cli/main_cli.py
