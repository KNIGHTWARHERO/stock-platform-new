import { NextResponse } from "next/server";
import { getServerSession } from "next-auth";
import { authOptions } from "@/app/api/auth/[...nextauth]/route";
import { prisma } from "@/server/prisma";
import { KycDraftSchema } from "@/server/validators";
import { encrypt } from "@/server/crypto";

export async function POST(req: Request) {
  try {
    // ✅ Check session
    const session = await getServerSession(authOptions);

    if (!session?.user?.email) {
      return NextResponse.json(
        { error: "Unauthorized" },
        { status: 401 }
      );
    }

    // ✅ Get user
    const user = await prisma.user.findUnique({
      where: { email: session.user.email },
    });

    if (!user) {
      return NextResponse.json(
        { error: "User not found" },
        { status: 401 }
      );
    }

    // ✅ Parse & validate request body
    const body = await req.json();
    const d = KycDraftSchema.parse(body);

    // ✅ Encrypt sensitive fields
    const payload = {
      panNumberEnc: encrypt(d.panNumber),
      aadhaarLast4Enc: encrypt(d.aadhaarLast4),
      fullNameEnc: encrypt(d.fullName),
      dobEnc: encrypt(d.dob),

      addressLine1Enc: encrypt(d.addressLine1),
      addressLine2Enc: d.addressLine2
        ? encrypt(d.addressLine2)
        : null,

      cityEnc: encrypt(d.city),
      stateEnc: encrypt(d.state),
      pincodeEnc: encrypt(d.pincode),
    };

    // ✅ Upsert KYC Draft
    const kyc = await prisma.kycSubmission.upsert({
      where: {
        userId_status: {
          userId: user.id,
          status: "DRAFT",
        },
      },
      update: payload,
      create: {
        userId: user.id,
        status: "DRAFT",
        ...payload,
      },
    });

    return NextResponse.json({
      ok: true,
      id: kyc.id,
    });
  } catch (error: any) {
    return NextResponse.json(
      {
        error: error.message || "Bad Request",
      },
      { status: 400 }
    );
  }
}