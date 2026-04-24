"""File containing classes for the telescope controller."""

import logging

import numpy as np

logger = logging.getLogger(__name__)


class PIDController:
    """PID controller.

    Attributes
    ----------
    kp : float
        Proportional gain.
    ki : float
        Integral gain.
    kd : float
        Derivative gain.
    setpoint : float
        Desired steady-state setpoint.
    output_low_limit : float
        Minimal output value of the PID.
    output_high_limit : float
        Maximal output value of the PID.
    cutoff_freq : float
        Frequency of the low-pass filter on the derivative term.
    alpha : float
        Ratio of the output allocated to newest control input vs previous control input.

    Methods
    -------
    compute(process_variable : float, dt : float) -> output : float
        Compute the next control input to apply.

    """

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        setpoint: float,
        output_low_limit: float,
        output_high_limit: float,
        cutoff_freq: float,
        alpha: float,
    ) -> None:
        """Initialize a PID controller with ARW, filtered derivative term and filtered output."""
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint
        self.low = output_low_limit
        self.high = output_high_limit
        self.tau = 1 / (2 * np.pi * cutoff_freq)
        self.alpha = alpha

        self.previous_error = 0
        self.previous_output = 0
        self.integral = 0
        self.derivative_filtered = 0

    def compute(
        self,
        process_variable: float,
        dt: float,
    ) -> float:
        """Compute new control input to apply.

        Parameters
        ----------
        process_variable : float
            Current value of the state to drive towards the desired setpoint.
        dt : float
            Time since last update.

        Returns
        -------
        The output to apply.

        """
        # Calculate error
        error = self.setpoint - process_variable

        # Proportional term
        proportional_term = self.kp * error

        # Integral term
        previous_integral = self.integral
        self.integral += error * dt
        integral_term = self.ki * self.integral

        # Derivative term
        derivative = (error - self.previous_error) / dt
        self.derivative_filtered = (1 - dt / (self.tau + dt)) * self.derivative_filtered + dt / (
            self.tau + dt
        ) * derivative
        derivative_term = self.kd * self.derivative_filtered

        # Compute total output
        output = proportional_term + integral_term + derivative_term

        # Apply ARW
        if output > self.high or output < self.low:
            logger.warning("Control output too big ! ARW saturates.")
            self.integral = previous_integral
            integral_term = self.ki * self.integral
            output = proportional_term + integral_term + derivative_term

        output = self.alpha * output + (1 - self.alpha) * self.previous_output
        output = max(self.low, min(self.high, output))

        # Update previous error
        self.previous_error = error
        self.previous_output = output

        logger.debug(
            "[PID] Error=%.6f, P=%.6f, I=%.6f, D=%.6f, Output=%.6f",
            error,
            proportional_term,
            integral_term,
            derivative_term,
            output,
        )

        return output


class IncrementalPIDController:
    """PID controller.

    Attributes
    ----------
    kp : float
        Proportional gain.
    ki : float
        Integral gain.
    kd : float
        Derivative gain.
    setpoint : float
        Desired steady-state setpoint.
    output_low_limit : float
        Minimal output value of the PID.
    output_high_limit : float
        Maximal output value of the PID.
    cutoff_freq : float
        Frequency of the low-pass filter on the derivative term.
    alpha : float
        Ratio of the output allocated to newest control input vs previous control input.

    Methods
    -------
    compute(process_variable : float, dt : float) -> output : float
        Compute the next control input to apply.

    """

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        setpoint: float,
        output_low_limit: float,
        output_high_limit: float,
        cutoff_freq: float,
        alpha: float,
    ) -> None:
        """Initialize a PID controller with ARW, filtered derivative term and filtered output."""
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint
        self.low = output_low_limit
        self.high = output_high_limit
        self.tau = 1 / (2 * np.pi * cutoff_freq)
        self.alpha = alpha

        self.previous_error = 0
        self.previous_previous_error = 0
        self.previous_output = 0
        self.derivative_filtered = 0

    def compute(
        self,
        process_variable: float,
        dt: float,
    ) -> float:
        """Compute new control input to apply.

        Parameters
        ----------
        process_variable : float
            Current value of the state to drive towards the desired setpoint.
        dt : float
            Time since last update.

        Returns
        -------
        The output to apply.

        """
        # Calculate error
        error = self.setpoint - process_variable

        # Proportional term
        proportional_term = self.kp * (error - self.previous_error)

        # Integral term
        integral_term = self.ki * error * dt

        # Derivative term
        derivative = (error - 2 * self.previous_error + self.previous_previous_error) / dt
        self.derivative_filtered = (1 - dt / (self.tau + dt)) * self.derivative_filtered + dt / (
            self.tau + dt
        ) * derivative
        derivative_term = self.kd * self.derivative_filtered

        # Compute total output
        delta_output = proportional_term + integral_term + derivative_term
        output = self.previous_output + delta_output
        output = self.alpha * output + (1 - self.alpha) * self.previous_output
        output = max(self.low, min(self.high, output))

        # Update previous error
        self.previous_previous_error = self.previous_error
        self.previous_error = error
        self.previous_output = output

        logger.debug(
            "[PID] Error=%.6f, P=%.6f, I=%.6f, D=%.6f, Output=%.6f",
            error,
            proportional_term,
            integral_term,
            derivative_term,
            output,
        )

        return output
