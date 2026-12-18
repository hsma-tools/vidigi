import random

import simpy
from sim_tools.distributions import Exponential, Lognormal

from vidigi.logging import EventLogger, TrialLogger
from vidigi.resources import VidigiStore


class g:
    """Parameters for a one-step clinic: patients arrive, wait for a free cubicle,
    are treated, and leave. Each patient is given a priority on arrival."""

    random_number_set = 42

    n_cubicles = 5
    trauma_treat_mean = 40
    trauma_treat_var = 5
    arrival_rate = 9
    prob_high_priority = 0.2

    sim_duration = 60 * 24 * 5  # five days, in minutes
    number_of_runs = 1


class Model:
    def __init__(self, run_number):
        self.env = simpy.Environment()
        self.run_number = run_number

        # Declaring priority as an entity attribute means it is logged once, on
        # arrival, and carried onto every later row for that patient.
        self.logger = EventLogger(
            env=self.env, run_number=run_number, entity_attributes=["priority"]
        )

        self.treatment_cubicles = VidigiStore(
            self.env,
            num_resources=g.n_cubicles,
            label="treatment_cubicle",
            logger=self.logger,
        )

        seed = (run_number + 1) * g.random_number_set
        self.inter_arrival_dist = Exponential(mean=g.arrival_rate, random_seed=seed)
        self.treat_dist = Lognormal(
            mean=g.trauma_treat_mean, stdev=g.trauma_treat_var, random_seed=seed
        )
        self.priority_rng = random.Random(seed)

    def generator_patient_arrivals(self):
        patient_id = 0
        while True:
            patient_id += 1
            self.env.process(self.attend_clinic(patient_id))
            yield self.env.timeout(self.inter_arrival_dist.sample())

    def attend_clinic(self, patient_id):
        priority = (
            "high" if self.priority_rng.random() < g.prob_high_priority else "low"
        )
        self.logger.log_arrival(entity_id=patient_id, priority=priority)
        self.logger.log_queue(entity_id=patient_id, event="treatment_wait_begins")

        with self.treatment_cubicles.request(entity_id=patient_id) as req:
            yield req
            yield self.env.timeout(self.treat_dist.sample())

        self.logger.log_departure(entity_id=patient_id)

    def run(self):
        self.env.process(self.generator_patient_arrivals())
        self.env.run(until=g.sim_duration)


class Trial:
    def __init__(self):
        self.trial_logger = TrialLogger()

    def run_trial(self):
        for run in range(g.number_of_runs):
            model = Model(run)
            model.run()
            self.trial_logger.add_log(model.logger)
