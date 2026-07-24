import { z } from "zod";

export const LoginSchema = z.object({
  email: z.string().email(),
  password: z.string().min(8),
});

export const KycDraftSchema = z.object({
  panNumber: z
    .string()
    .regex(/^[A-Z]{5}[0-9]{4}[A-Z]{1}$/, "Invalid PAN format"),

  aadhaarLast4: z
    .string()
    .regex(/^[0-9]{4}$/, "Must be last 4 digits"),

  fullName: z.string().min(1, "Full name is required"),

  dob: z.string(), // can upgrade later to date validation

  addressLine1: z.string().min(1),
  addressLine2: z.string().optional(),

  city: z.string().min(1),
  state: z.string().min(1),

  pincode: z
    .string()
    .regex(/^[0-9]{6}$/, "Invalid pincode"),
});

export const RequestOtpSchema = z.object({
  phone: z.string().min(10),
});

export const VerifyOtpSchema = z.object({
  phone: z.string().min(10),
  code: z.string().min(4),
});