package observation

import "math"

// RegistrationTransform maps observed camera pixels into the immutable
// ZoneSpec reference coordinates. It is shared by the live and replay
// adapters so geometry qualification cannot drift between them.
type RegistrationTransform struct {
	TranslationX    float64
	TranslationY    float64
	RotationDegrees float64
	Scale           float64
}

// RegisterBBox maps one observed detector AABB into reference coordinates.
// It mirrors the production scene-registration contract: map the center by the
// inverse similarity and undo the rotated rectangle envelope once.
func (t RegistrationTransform) RegisterBBox(box BBox) (BBox, bool) {
	if !box.valid() || !t.valid() {
		return BBox{}, false
	}
	centerX, centerY, ok := t.observedToReference(box.X+box.W/2, box.Y+box.H/2)
	if !ok {
		return BBox{}, false
	}

	radians := math.Abs(t.RotationDegrees) * math.Pi / 180
	c, s := math.Cos(radians), math.Sin(radians)
	determinant := c*c - s*s
	if !finite(determinant) || math.Abs(determinant) <= 1e-9 {
		return BBox{}, false
	}
	observedW, observedH := box.W/t.Scale, box.H/t.Scale
	referenceW := (c*observedW - s*observedH) / determinant
	referenceH := (c*observedH - s*observedW) / determinant
	if !finite(referenceW) || !finite(referenceH) {
		return BBox{}, false
	}
	if referenceW <= 0 || referenceH <= 0 {
		referenceW, referenceH = observedW, observedH
	}
	return BBox{
		X: centerX - referenceW/2, Y: centerY - referenceH/2,
		W: referenceW, H: referenceH,
	}, true
}

func (t RegistrationTransform) valid() bool {
	return finite(t.TranslationX) && finite(t.TranslationY) &&
		finite(t.RotationDegrees) && finite(t.Scale) && t.Scale > 1e-9
}

func (t RegistrationTransform) observedToReference(x, y float64) (float64, float64, bool) {
	if !finite(x) || !finite(y) || !t.valid() {
		return 0, 0, false
	}
	radians := t.RotationDegrees * math.Pi / 180
	a, b := t.Scale*math.Cos(radians), t.Scale*math.Sin(radians)
	denominator := a*a + b*b
	if denominator <= 1e-12 {
		return 0, 0, false
	}
	dx, dy := x-t.TranslationX, y-t.TranslationY
	return (a*dx + b*dy) / denominator, (-b*dx + a*dy) / denominator, true
}
