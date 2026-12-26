"""Pydantic request and response models for authentication routes."""

from pydantic import BaseModel, ConfigDict, Field


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    employee_id: str = Field(min_length=4, max_length=10, pattern=r"^E[0-9]{3,}$")
    password: str = Field(min_length=1, max_length=1024)


class LoginResponse(BaseModel):
    employee_id: str
    role: str


class UserResponse(BaseModel):
    employee_id: str
    role: str
    full_name: str
