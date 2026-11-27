using System;
using System.Collections.Generic;
using System.Linq;
using Autodesk.Revit.DB;
using ScanToBimRevit.Models;

namespace ScanToBimRevit.Factories
{
    public class DirectShapeFactory
    {
        private const double MetersToFeet = 3.280839895013123;
        private readonly Document _doc;

        public DirectShapeFactory(Document doc)
        {
            _doc = doc ?? throw new ArgumentNullException(nameof(doc));
        }

        public List<DirectShape> CreateDirectShapes(IEnumerable<DirectShapeDto> directShapeDtos)
        {
            var createdDirectShapes = new List<DirectShape>();

            foreach (var dsDto in directShapeDtos)
            {
                var catId = new ElementId(BuiltInCategory.OST_GenericModel);
                if (string.Equals(dsDto.Category, "StructuralFraming", StringComparison.OrdinalIgnoreCase))
                {
                    catId = new ElementId(BuiltInCategory.OST_StructuralFraming);
                }

                var directShape = DirectShape.CreateElement(_doc, catId);
                directShape.ApplicationId = "ScanToBim";
                directShape.ApplicationDataId = dsDto.Id;

                try
                {
                    if (dsDto.MeshVertices.Count >= 3 && dsDto.MeshTriangles.Count >= 1)
                    {
                        var builder = new TessellatedShapeBuilder();
                        builder.OpenConnectedFaceSet(true);

                        foreach (var tri in dsDto.MeshTriangles)
                        {
                            if (tri.Count < 3) continue;
                            var v0 = dsDto.MeshVertices[tri[0]];
                            var v1 = dsDto.MeshVertices[tri[1]];
                            var v2 = dsDto.MeshVertices[tri[2]];

                            var p0 = new XYZ(v0[0] * MetersToFeet, v0[1] * MetersToFeet, v0[2] * MetersToFeet);
                            var p1 = new XYZ(v1[0] * MetersToFeet, v1[1] * MetersToFeet, v1[2] * MetersToFeet);
                            var p2 = new XYZ(v2[0] * MetersToFeet, v2[1] * MetersToFeet, v2[2] * MetersToFeet);

                            builder.AddFace(new TessellatedFace(new List<XYZ> { p0, p1, p2 }, ElementId.InvalidElementId));
                        }

                        builder.CloseConnectedFaceSet();
                        builder.Target = TessellatedShapeBuilderTarget.Mesh;
                        builder.Fallback = TessellatedShapeBuilderFallback.Mesh;
                        builder.Build();

                        var result = builder.GetBuildResult();
                        directShape.SetShape(result.GetGeometricalObjects());
                    }

                    var commentsParam = directShape.get_Parameter(BuiltInParameter.ALL_MODEL_INSTANCE_COMMENTS);
                    if (commentsParam != null && !commentsParam.IsReadOnly)
                    {
                        commentsParam.Set($"[Scan-to-BIM Fallback] ID: {dsDto.Id} | Category: {dsDto.Category} | Conf: {dsDto.Confidence:P0}");
                    }

                    createdDirectShapes.Add(directShape);
                }
                catch
                {
                    // Ignore non-manifold mesh artifacts
                }
            }

            return createdDirectShapes;
        }
    }
}
